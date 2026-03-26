from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .io import load_rgb_image, safe_path_exists
from .manifest import CaseRecord
from .tamper_augment import TamperAugmentConfig, synthesize_tamper_rgb


@dataclass(frozen=True)
class MultimodalDatasetConfig:
    image_size: int = 224
    use_synthetic_tamper: bool = True
    synth_prob: float = 0.35
    tamper_cfg: TamperAugmentConfig = TamperAugmentConfig()


class MultimodalCaseDataset(Dataset):
    def __init__(
        self,
        records: list[CaseRecord],
        cfg: MultimodalDatasetConfig,
        split: str = "train",
    ):
        self.records = records
        self.cfg = cfg
        self.split = split

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")

        if split == "train":
            self.tf = transforms.Compose(
                [
                    transforms.Resize((cfg.image_size + 32, cfg.image_size + 32)),
                    transforms.RandomCrop((cfg.image_size, cfg.image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=8),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.tf = transforms.Compose(
                [
                    transforms.Resize((cfg.image_size, cfg.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.records)

    def _maybe_synth_tamper(self, img: Image.Image, label: int) -> tuple[Image.Image, int]:
        # If the sample is authentic, we can synthesize a tampered version to enrich the positive class.
        if not self.cfg.use_synthetic_tamper:
            return img, label
        if self.split != "train":
            return img, label
        if label != 0:
            return img, label
        if np.random.rand() > self.cfg.synth_prob:
            return img, label

        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        tampered_rgb, _mask = synthesize_tamper_rgb(rgb, self.cfg.tamper_cfg)
        return Image.fromarray(tampered_rgb), 1

    def _load_modality(self, path: Optional[str], label: int) -> Optional[torch.Tensor]:
        if not safe_path_exists(path):
            return None
        img = load_rgb_image(path)
        img, _label2 = self._maybe_synth_tamper(img, label)
        return self.tf(img)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        ct = self._load_modality(r.ct_path, r.label)
        mri = self._load_modality(r.mri_path, r.label)
        xray = self._load_modality(r.xray_path, r.label)

        # Enforce that at least one modality exists
        if ct is None and mri is None and xray is None:
            raise FileNotFoundError(f"Case {r.case_id} has no valid modality paths.")

        y = torch.tensor(int(r.label), dtype=torch.long)
        return {"case_id": r.case_id, "ct": ct, "mri": mri, "xray": xray, "label": y, "dicom_path": r.dicom_path}


def collate_multimodal(batch: list[dict]):
    # pad missing modalities with None; keep tensors as stacked where present
    case_ids = [b["case_id"] for b in batch]
    labels = torch.stack([b["label"] for b in batch], dim=0)
    dicom_paths = [b.get("dicom_path") for b in batch]

    def stack_or_none(key: str) -> Optional[torch.Tensor]:
        xs = [b[key] for b in batch]
        if all(x is None for x in xs):
            return None
        # for missing ones, fill zeros (so shape aligns); model will mask them
        ref = next(x for x in xs if x is not None)
        filled = [x if x is not None else torch.zeros_like(ref) for x in xs]
        return torch.stack(filled, dim=0)

    return {
        "case_id": case_ids,
        "label": labels,
        "ct": stack_or_none("ct"),
        "mri": stack_or_none("mri"),
        "xray": stack_or_none("xray"),
        "dicom_path": dicom_paths,
    }

