from __future__ import annotations

import cv2
import numpy as np


def apply_processing(image: np.ndarray, method: str) -> np.ndarray:
    """Apply one classical image-processing method."""
    image = np.asarray(image, dtype=np.uint8)

    if method == "원본":
        return image
    if method == "Median Filter":
        return cv2.medianBlur(image, 5)
    if method == "Gaussian Filter":
        return cv2.GaussianBlur(image, (5, 5), 0)
    if method == "CLAHE":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    if method == "Canny Edge":
        return cv2.Canny(image, 50, 150)
    if method == "Otsu Threshold":
        _, threshold = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return threshold
    raise ValueError(f"지원하지 않는 처리 방법입니다: {method}")


def roi_statistics(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Calculate simple statistics inside a boolean ROI mask."""
    pixels = np.asarray(image)[np.asarray(mask, dtype=bool)]
    if pixels.size == 0:
        return {"pixel_count": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "pixel_count": float(pixels.size),
        "mean": float(pixels.mean()),
        "std": float(pixels.std()),
        "min": float(pixels.min()),
        "max": float(pixels.max()),
    }


def dice_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Calculate Dice overlap for two binary masks."""
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    denom = pred.sum() + ref.sum()
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(pred, ref).sum() / denom)

