from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    label: int  # 0 authentic, 1 tampered
    ct_path: Optional[str]
    mri_path: Optional[str]
    xray_path: Optional[str]
    dicom_path: Optional[str]


def _norm_path(p: object) -> Optional[str]:
    if p is None:
        return None
    s = str(p).strip()
    if not s or s.lower() in {"nan", "none"}:
        return None
    return s


def load_manifest_csv(manifest_path: str | Path) -> list[CaseRecord]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    required = {"case_id", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    def col(name: str) -> Optional[pd.Series]:
        return df[name] if name in df.columns else None

    ct = col("ct_path")
    mri = col("mri_path")
    xray = col("xray_path")
    dicom = col("dicom_path")

    records: list[CaseRecord] = []
    for i in range(len(df)):
        records.append(
            CaseRecord(
                case_id=str(df.loc[i, "case_id"]),
                label=int(df.loc[i, "label"]),
                ct_path=_norm_path(ct.loc[i]) if ct is not None else None,
                mri_path=_norm_path(mri.loc[i]) if mri is not None else None,
                xray_path=_norm_path(xray.loc[i]) if xray is not None else None,
                dicom_path=_norm_path(dicom.loc[i]) if dicom is not None else None,
            )
        )
    return records

