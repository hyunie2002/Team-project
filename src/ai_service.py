from __future__ import annotations

import numpy as np


def predict_segmentation(image: np.ndarray) -> np.ndarray:
    """Run the selected public cardiac MRI segmentation model.

    This function is intentionally a clear integration point. The model,
    checkpoint, input normalization, and output post-processing must be
    documented before replacing this placeholder.
    """
    raise NotImplementedError(
        "AI 모델을 선택한 뒤 predict_segmentation()을 구현하세요."
    )

