import numpy as np

from src.augment import augment_batch_nchw
from src.config import SEED


def test_augment_pres_sh_dtype_and_dsn_mutate_input():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(8, 3, 32, 32)).astype(np.float32)
    x_orig = x.copy()
    out = augment_batch_nchw(x, rng)

    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert np.array_equal(x, x_orig)
    assert not np.allclose(out, x)
