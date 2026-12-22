from src.torch import verify_b1_numpy_vs_pytorch
from src.config import SEED

def test_b1_numpy_vs_pytorch_float64():
    diffs = verify_b1_numpy_vs_pytorch(seed=SEED)
    assert max(diffs.values()) < 1e-6
    