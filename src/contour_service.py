from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np


def parse_contour_text(data: bytes) -> np.ndarray:
    """Read Sunnybrook manual contour text files containing x y coordinates."""
    points: list[tuple[float, float]] = []
    text = data.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        values = line.strip().replace(",", " ").split()
        if len(values) < 2:
            continue
        try:
            points.append((float(values[0]), float(values[1])))
        except ValueError:
            continue
    if len(points) < 3:
        raise ValueError("윤곽선 좌표를 3개 이상 찾지 못했습니다.")
    return np.asarray(points, dtype=np.float32)


def contour_to_mask(points: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Rasterize a polygon contour into a boolean mask."""
    height, width = image_shape[:2]
    polygon = np.rint(points).astype(np.int32)
    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)
