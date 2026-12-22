import numpy as np

from src.config import SEED
from src.nn.gradcheck import check_model_grads
from src.nn.layers import BatchNorm1d, Dropout, FullyConnected, ReLU
from src.nn.model import Sequential


def test_arch_gradcheck_and_zero_grad_bias():
    rng = np.random.default_rng(SEED)
    drop = Dropout(p=0.3, rng=rng)
    drop.fixed_mask = (rng.random((6, 8)) >= 0.3).astype(np.float64)

    model = Sequential(
        [
            FullyConnected(12, 8, rng=rng),
            BatchNorm1d(8),
            ReLU(),
            drop,
            FullyConnected(8, 8, rng=rng),
            BatchNorm1d(8),
            ReLU(),
            FullyConnected(8, 5, rng=rng),
        ]
    )
    x = rng.normal(size=(6, 12))
    y = rng.integers(0, 5, size=(6,))

    results = check_model_grads(model, x, y, reg_strength=1e-2)
    assert all(rel < 1e-5 for rel, _ in results.values())

    model.compute_loss_and_grads(x, y, reg_strength=1e-2)
    np_map = model.named_params()
    assert np.max(np.abs(np_map["0_FullyConnected.b"].grad)) < 1e-14
    assert np.max(np.abs(np_map["4_FullyConnected.b"].grad)) < 1e-14
    assert np.max(np.abs(np_map["7_FullyConnected.b"].grad)) > 1e-3
