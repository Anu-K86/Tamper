from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import torch
from torchvision import transforms

from .dicom_metadata import dicom_inconsistency_checks, read_dicom_metadata
from .io import load_rgb_image, safe_path_exists
from .manifest import load_manifest_csv
from .models import FusionConfig, MultimodalFusionTransformer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate forensic report for one case_id from manifest.")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--case-id", type=str, required=True)
    p.add_argument("--ckpt", type=str, default="multimodal_fusion_best.pth")
    return p.parse_args()


def _load_tensor(path: Optional[str], image_size: int) -> Optional[torch.Tensor]:
    if not safe_path_exists(path):
        return None
    tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img = load_rgb_image(path)
    return tf(img).unsqueeze(0)


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_manifest_csv(args.manifest)
    rec = next((r for r in records if r.case_id == args.case_id), None)
    if rec is None:
        raise SystemExit(f"case_id not found: {args.case_id}")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    image_size = int(ckpt.get("image_size", 224))
    fusion_cfg = FusionConfig(**ckpt.get("fusion", {}))

    model = MultimodalFusionTransformer(num_classes=2, cfg=fusion_cfg, backbone_name="resnet18")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ct = _load_tensor(rec.ct_path, image_size)
    mri = _load_tensor(rec.mri_path, image_size)
    xray = _load_tensor(rec.xray_path, image_size)

    with torch.no_grad():
        logits = model(
            ct=ct.to(device) if ct is not None else None,
            mri=mri.to(device) if mri is not None else None,
            xray=xray.to(device) if xray is not None else None,
        )
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
        pred = int(torch.argmax(logits, dim=1).item())

    report: dict[str, Any] = {
        "case_id": rec.case_id,
        "prediction": "tampered" if pred == 1 else "authentic",
        "confidence": float(max(probs)),
        "probabilities": {"authentic": float(probs[0]), "tampered": float(probs[1])},
        "modalities_present": {
            "ct": safe_path_exists(rec.ct_path),
            "mri": safe_path_exists(rec.mri_path),
            "xray": safe_path_exists(rec.xray_path),
        },
    }

    if safe_path_exists(rec.dicom_path):
        meta = read_dicom_metadata(rec.dicom_path)
        report["dicom_metadata"] = meta.__dict__
        report["dicom_checks"] = dicom_inconsistency_checks(meta, expected_modality=None)
    else:
        report["dicom_metadata"] = None
        report["dicom_checks"] = {"warnings": ["No DICOM provided for metadata checks"], "warning_count": 1}

    out = Path(f"forensic_report_{rec.case_id}.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out))


if __name__ == "__main__":
    main()

