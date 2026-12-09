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


def make_otsu_roi(image: np.ndarray) -> np.ndarray:
    """Create a simple, non-AI ROI candidate for an educational baseline."""
    gray = np.asarray(image, dtype=np.uint8)
    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = threshold > 0

    # If the bright region is most of the image, the background was selected.
    if float(mask.mean()) > 0.5:
        mask = ~mask

    kernel = np.ones((5, 5), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return largest_component(cleaned > 0)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected component in a binary mask."""
    binary = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return binary.astype(bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 80, 40)) -> np.ndarray:
    """Render a colored ROI overlay and boundary on a grayscale image."""
    gray = np.asarray(image, dtype=np.uint8)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    binary = np.asarray(mask, dtype=bool)
    color_layer = np.zeros_like(base)
    color_layer[:, :] = np.array(color, dtype=np.uint8)
    base[binary] = (0.55 * base[binary] + 0.45 * color_layer[binary]).astype(np.uint8)
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, color, 2)
    return base


def mask_area_mm2(mask: np.ndarray, pixel_spacing: list[float]) -> float | None:
    """Calculate ROI area when DICOM pixel spacing is available."""
    if len(pixel_spacing) < 2:
        return None
    return float(np.asarray(mask, dtype=bool).sum() * pixel_spacing[0] * pixel_spacing[1])


def dice_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Calculate Dice overlap for two binary masks."""
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    denom = pred.sum() + ref.sum()
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(pred, ref).sum() / denom)

