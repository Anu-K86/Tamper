from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import MultimodalCaseDataset, MultimodalDatasetConfig, collate_multimodal
from .manifest import load_manifest_csv
from .models import FusionConfig, MultimodalFusionTransformer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train multimodal fusion tamper detector (CT/MRI/X-ray).")
    p.add_argument("--manifest", type=str, required=True, help="Path to multimodal_manifest.csv")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--no-synth", action="store_true", help="Disable synthetic tamper augmentation")
    p.add_argument("--out", type=str, default="multimodal_fusion_best.pth")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    records = load_manifest_csv(args.manifest)
    y = [r.label for r in records]
    train_recs, val_recs = train_test_split(records, test_size=0.2, random_state=42, stratify=y)

    ds_cfg = MultimodalDatasetConfig(
        image_size=args.image_size,
        use_synthetic_tamper=not args.no_synth,
    )
    train_ds = MultimodalCaseDataset(train_recs, ds_cfg, split="train")
    val_ds = MultimodalCaseDataset(val_recs, ds_cfg, split="val")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_multimodal)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_multimodal)

    model = MultimodalFusionTransformer(num_classes=2, cfg=FusionConfig(), backbone_name="resnet18").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        tr_correct = 0
        tr_total = 0
        tr_loss = 0.0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs} [train]")
        for b in pbar:
            yb = b["label"].to(device)
            logits = model(
                ct=b["ct"].to(device) if b["ct"] is not None else None,
                mri=b["mri"].to(device) if b["mri"] is not None else None,
                xray=b["xray"].to(device) if b["xray"] is not None else None,
            )
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

            tr_loss += float(loss.item())
            pred = logits.argmax(dim=1)
            tr_total += int(yb.numel())
            tr_correct += int((pred == yb).sum().item())
            pbar.set_postfix(loss=tr_loss / max(1, tr_total), acc=100.0 * tr_correct / max(1, tr_total))

        model.eval()
        va_correct = 0
        va_total = 0
        with torch.no_grad():
            for b in tqdm(val_dl, desc=f"Epoch {epoch+1}/{args.epochs} [val]"):
                yb = b["label"].to(device)
                logits = model(
                    ct=b["ct"].to(device) if b["ct"] is not None else None,
                    mri=b["mri"].to(device) if b["mri"] is not None else None,
                    xray=b["xray"].to(device) if b["xray"] is not None else None,
                )
                pred = logits.argmax(dim=1)
                va_total += int(yb.numel())
                va_correct += int((pred == yb).sum().item())

        va_acc = 100.0 * va_correct / max(1, va_total)
        print(f"Epoch {epoch+1}: val acc = {va_acc:.2f}%")
        if va_acc > best:
            best = va_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "fusion": FusionConfig().__dict__,
                    "image_size": args.image_size,
                },
                args.out,
            )
            print(f"✓ Saved best checkpoint to {args.out} (val acc {best:.2f}%)")


if __name__ == "__main__":
    main()

