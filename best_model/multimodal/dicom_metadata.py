from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class DicomMetadata:
    modality: Optional[str]
    manufacturer: Optional[str]
    model_name: Optional[str]
    study_date: Optional[str]
    series_date: Optional[str]


def _get_str(ds: Any, tag: str) -> Optional[str]:
    try:
        v = getattr(ds, tag, None)
        if v is None:
            return None
        s = str(v).strip()
        return s or None
    except Exception:
        return None


def read_dicom_metadata(dicom_path: str | Path) -> DicomMetadata:
    p = Path(dicom_path)
    if not p.exists():
        raise FileNotFoundError(f"DICOM not found: {p}")

    try:
        import pydicom  # type: ignore
    except Exception as e:
        raise ImportError("pydicom is required for DICOM metadata checks. Install it via requirements.txt") from e

    ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
    return DicomMetadata(
        modality=_get_str(ds, "Modality"),
        manufacturer=_get_str(ds, "Manufacturer"),
        model_name=_get_str(ds, "ManufacturerModelName"),
        study_date=_get_str(ds, "StudyDate"),
        series_date=_get_str(ds, "SeriesDate"),
    )


def dicom_inconsistency_checks(meta: DicomMetadata, expected_modality: Optional[str]) -> dict[str, Any]:
    findings: dict[str, Any] = {"expected_modality": expected_modality, "dicom_modality": meta.modality}
    warnings: list[str] = []

    if expected_modality and meta.modality and expected_modality.upper() != meta.modality.upper():
        warnings.append(f"Modality mismatch: expected {expected_modality} but DICOM says {meta.modality}")

    if meta.manufacturer is None or meta.model_name is None:
        warnings.append("Missing device identifiers (Manufacturer / ManufacturerModelName)")

    if meta.study_date is None and meta.series_date is None:
        warnings.append("Missing acquisition date tags (StudyDate/SeriesDate)")

    findings["warnings"] = warnings
    findings["warning_count"] = len(warnings)
    return findings

