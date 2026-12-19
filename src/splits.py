from pathlib import Path
import numpy as np

from .config import NUM_CLASSES, SEED

def extract_track_key(
        sample_path: str,
        label: int
) -> str:
    track_id = Path(sample_path).name.split('_')[0]
    return f"{label:02d}_{track_id}"

def make_track_split(
    y: np.ndarray,
    track_keys: np.ndarray,
    val_frac: float = 0.2,
    seed: int = SEED,
    num_classes: int = NUM_CLASSES
) -> tuple[np.ndarray, np.ndarray]:
    """Split idxs by phys track, strat per class"""
    rng = np.random.default_rng(seed)
    train_tracks: set[str] = set()
    val_tracks: set[str] = set()

    for cls in range(num_classes):
        cls_tracks = np.unique(track_keys[y == cls])
        perm = rng.permutation(cls_tracks)
        n_val = max(1, int(round(val_frac * len(perm))))
        val_tracks.update(perm[:n_val].tolist())
        train_tracks.update(perm[n_val:].tolist())
        
    assert train_tracks.isdisjoint(val_tracks), "Track leakage!!"

    train_idx = np.array([i for i, tk in enumerate(track_keys) if tk in train_tracks], dtype=np.int64)
    val_idx = np.array([i for i, tk in enumerate(track_keys) if tk in val_tracks], dtype=np.int64)
    return train_idx, val_idx

def make_random_split(
    y: np.ndarray,
    val_frac: float = 0.2,
    seed: int = SEED,
    num_classes: int = NUM_CLASSES
) -> tuple[np.ndarray, np.ndarray]:
    """Random split, strat per class"""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for cls in range(num_classes):
        cls_idx = np.where(y == cls)[0]
        perm = rng.permutation(cls_idx)
        n_val = max(1, int(round(val_frac * len(perm))))
        val_idx.append(perm[:n_val])
        train_idx.append(perm[n_val:])

    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))
