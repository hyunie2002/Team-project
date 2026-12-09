from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np


MODEL_URL = (
    "https://huggingface.co/MONAI/ventricular_short_axis_3label/"
    "resolve/eefc17c8e002cc8a567bbfce8f02d7d3116408f4/models/model.pt"
)
MODEL_PATH = Path("models/ventricular_short_axis_3label_model.pt")


def ensure_model(model_path: str | Path = MODEL_PATH) -> Path:
    """Download the public MONAI cardiac model only when AI is requested."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".download")
    with urlopen(MODEL_URL, timeout=60) as response, temporary_path.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    temporary_path.replace(path)
    return path


@lru_cache(maxsize=1)
def _load_model(model_path: str):
    import torch
    from monai.networks.nets import UNet

    network = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        state_dict = {
            key.removeprefix("module."): value for key, value in state_dict.items()
        }
        network.load_state_dict(state_dict, strict=False)
    elif isinstance(checkpoint, torch.nn.Module):
        network = checkpoint
    else:
        raise ValueError("공개 모델 가중치 형식을 해석하지 못했습니다.")
    network.eval()
    return network


def predict_segmentation(image: np.ndarray, model_path: str | Path = MODEL_PATH) -> np.ndarray:
    """Return a 0-background/1-LV pool/2-myocardium/3-RV label mask."""
    import torch

    source = np.asarray(image, dtype=np.float32)
    height, width = source.shape[:2]
    low, high = np.percentile(source, [1, 99])
    if high <= low:
        high = low + 1.0
    source = np.clip((source - low) / (high - low), 0, 1)
    resized = cv2.resize(source, (256, 256), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float()

    model_file = ensure_model(model_path)
    network = _load_model(str(model_file))
    with torch.inference_mode():
        prediction = torch.argmax(network(tensor), dim=1)[0].cpu().numpy().astype(np.uint8)

    if (height, width) != (256, 256):
        prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_NEAREST)
    return prediction


def class_mask(prediction: np.ndarray, class_id: int) -> np.ndarray:
    """Extract one anatomical class from the multi-class prediction."""
    return np.asarray(prediction) == int(class_id)

