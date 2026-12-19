from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torchvision

from .config import IMG_SIZE, DATA_DIR
from .splits import extract_track_key

@dataclass
class GTSRBData:
    X_train_all: np.ndarray # (26640, 32, 32, 3) uint8
    y_train_all: np.ndarray # (26640,) int64
    track_keys: np.ndarray # (26640,) str "cc_ttttt"
    X_test: np.ndarray # (12630, 32, 32, 3) uint8
    y_test: np.ndarray # (12630,) int64

def load_gtsrb(
    data_dir: Path = DATA_DIR,
    img_size: int = IMG_SIZE,
    use_cache: bool = True
) -> GTSRBData:
    """Load GTSRB, resize, cache to npz"""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / f"gtsrb_{img_size}_cache.npz"

    if use_cache and cache_path.exists():
        print(f"Loading GTSRB from cache: {cache_path}")
        npz = np.load(cache_path, allow_pickle=True)
        return GTSRBData(
            X_train_all=npz['X_train_all'],
            y_train_all=npz['y_train_all'],
            track_keys=npz['track_keys'],
            X_test=npz['X_test'],
            y_test=npz['y_test']
        )

    ds_train = torchvision.datasets.GTSRB(root=str(data_dir), split='train', download=True)
    ds_test = torchvision.datasets.GTSRB(root=str(data_dir), split='test', download=True)

    X_train = np.empty((len(ds_train), img_size, img_size, 3), dtype=np.uint8)
    y_train = np.empty((len(ds_train),), dtype=np.int64)
    track_keys = np.empty((len(ds_train),), dtype="<U8")

    for i, (path_str, label) in enumerate(ds_train._samples):
        with Image.open(path_str) as img:
            img = img.convert('RGB').resize((img_size, img_size), Image.Resampling.BILINEAR)
            X_train[i] = np.asarray(img, dtype=np.uint8)
            y_train[i] = int(label)
            track_keys[i] = extract_track_key(path_str, label)

    X_test = np.empty((len(ds_test), img_size, img_size, 3), dtype=np.uint8)
    y_test = np.empty((len(ds_test),), dtype=np.int64)
    for i, (path_str, label) in enumerate(ds_test._samples):
        with Image.open(path_str) as img:
            img = img.convert('RGB').resize((img_size, img_size), Image.Resampling.BILINEAR)
            X_test[i] = np.asarray(img, dtype=np.uint8)
            y_test[i] = int(label)

    if use_cache:
        print(f"Caching GTSRB to: {cache_path}")
        np.savez_compressed(
            cache_path,
            X_train_all=X_train,
            y_train_all=y_train,
            track_keys=track_keys,
            X_test=X_test,
            y_test=y_test
        )

    return GTSRBData(X_train, y_train, track_keys, X_test, y_test)

def process_nchw(
    x_uint8: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
    standardize: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N,H,W,C) uint8 -> (N,C,H,W) float32, optionally standardize. Fit mean/std ONLY on train split."""
    x = np.transpose(x_uint8.astype(np.float32)/ 255.0, (0, 3, 1, 2)) # (N,H,W,C) -> (N,C,H,W)
    if standardize:
        img_mean = np.mean(x, axis=(1,2,3), keepdims = True)
        img_std = np.std(x, axis=(1,2,3), keepdims = True) + 1e-4
        x = (x - img_mean) / img_std

    if mean is None or std is None:
        mean = np.mean(x, axis=(0,1,2), keepdims=True).astype(np.float32)
        std = (np.std(x, axis=(0,1,2), keepdims=True) + 1e-6).astype(np.float32)

    x_norm = np.ascontiguousarray((x - mean) / std, dtype=np.float32)
    return x_norm, mean, std