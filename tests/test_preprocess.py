import numpy as np

from src.config import IMG_SIZE, SEED
from src.data import process_nchw


def test_process_nchw_shapes_and_stats():
    rng = np.random.default_rng(SEED)
    x_train = rng.integers(0, 256, size=(16, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    x_val = rng.integers(0, 256, size=(8, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    x_train_norm, mean, std = process_nchw(x_train)
    x_val_norm, _, _ = process_nchw(x_val, mean=mean, std=std)

    assert x_train_norm.shape == (16, 3, IMG_SIZE, IMG_SIZE)
    assert x_val_norm.shape == (8, 3, IMG_SIZE, IMG_SIZE)
    assert x_train_norm.dtype == np.float32
    assert x_train_norm.flags["C_CONTIGUOUS"]

    assert mean.shape == (1, 3, 1, 1)
    assert std.shape == (1, 3, 1, 1)
    assert np.allclose(x_train_norm.mean(axis=(0, 2, 3)), 0.0, atol=1e-5)
    assert np.allclose(x_train_norm.std(axis=(0, 2, 3)), 1.0, atol=1e-4)


def test_preprocess_uses_train_stats_for_val():
    rng = np.random.default_rng(SEED)
    x_train = rng.integers(0, 100, size=(10, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    x_val = rng.integers(150, 256, size=(6, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    _, mean, std = process_nchw(x_train, standardize=False)
    x_val_norm, mean_out, std_out = process_nchw(x_val, mean=mean, std=std, standardize=False)

    assert np.array_equal(mean_out, mean)
    assert np.array_equal(std_out, std)
    assert x_val_norm.mean() > 1.0
