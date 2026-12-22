from src.config import SEED
from src.pt import verify_b1_numpy_vs_pytorch


def test_b1_numpy_vs_pytorch_float64():
    diffs = verify_b1_numpy_vs_pytorch(seed=SEED)
    assert max(diffs.values()) < 1e-6
