from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pydicom


def load_dicom(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load one DICOM object and return a display-ready pixel array and metadata."""
    dataset = pydicom.dcmread(str(path))
    if not hasattr(dataset, "PixelData"):
        raise ValueError("픽셀 데이터가 없는 DICOM 객체입니다.")

    pixels = dataset.pixel_array.astype(np.float32)
    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    pixels = pixels * slope + intercept

    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = pixels.max() - pixels

    metadata = {
        "patient_id": str(getattr(dataset, "PatientID", "")),
        "study_date": str(getattr(dataset, "StudyDate", "")),
        "modality": str(getattr(dataset, "Modality", "")),
        "study_uid": str(getattr(dataset, "StudyInstanceUID", "")),
        "series_uid": str(getattr(dataset, "SeriesInstanceUID", "")),
        "sop_uid": str(getattr(dataset, "SOPInstanceUID", "")),
        "rows": int(getattr(dataset, "Rows", pixels.shape[-2])),
        "columns": int(getattr(dataset, "Columns", pixels.shape[-1])),
        "frames": int(getattr(dataset, "NumberOfFrames", 1)),
        "pixel_spacing": [float(v) for v in getattr(dataset, "PixelSpacing", [])],
    }
    return pixels, metadata


def normalize_for_display(pixels: np.ndarray) -> np.ndarray:
    """Normalize a pixel array to uint8 for Streamlit display."""
    values = np.asarray(pixels, dtype=np.float32)
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = (values - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)

