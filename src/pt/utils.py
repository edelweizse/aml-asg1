import numpy as np
import torch

from ..config import SEED


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_channel_mean_std(images_hwc: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Per-channel RGB mean and std on [0, 1] scale (fit ONLY on training split)."""
    x = images_hwc.astype(np.float32) / 255.0
    mean = tuple(float(v) for v in x.mean(axis=(0, 1, 2)))
    std = tuple(float(v) for v in x.std(axis=(0, 1, 2)))
    return mean, std
