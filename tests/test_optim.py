import numpy as np

from src.config import SEED
from src.nn.layers import BatchNorm1d, FullyConnected, ReLU
from src.nn.model import Sequential
from src.nn.optim import SGD, Adam, CosineAnnealingLR


def test_overfit_32_samples_adam():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(32, 64))
    y = rng.integers(0, 10, size=(32,))
    model = Sequential(
        [
            FullyConnected(64, 64, rng=rng, dtype=np.float32),
            BatchNorm1d(64, dtype=np.float32),
            ReLU(),
            FullyConnected(64, 10, rng=rng, dtype=np.float32),
        ]
    )
    opt = Adam(model.params(), lr=1e-2)
    best_acc = 0.0
    for _ in range(20):
        _, logits = model.compute_loss_and_grads(x, y)
        opt.step()
        best_acc = max(best_acc, float(np.mean(np.argmax(logits, axis=1) == y)))
    assert best_acc == 1.0


def test_sgd_momentum_and_cosine_lr_decr_loss():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(16, 8))
    y = rng.integers(0, 3, size=(16,))
    model = Sequential([FullyConnected(8, 3, rng=rng)])
    opt = SGD(model.params(), lr=1e-1, momentum=0.9)
    sched = CosineAnnealingLR(opt, total_epochs=10, min_lr=1e-3)
    loss_0, _ = model.compute_loss_and_grads(x, y)
    for _ in range(10):
        loss, _ = model.compute_loss_and_grads(x, y)
        opt.step()
        sched.step()
    assert loss < loss_0
    assert np.isclose(opt.lr, 1e-3)
