import numpy as np

from src.config import SEED
from src.nn.layers import BatchNorm1d, FullyConnected, ReLU
from src.nn.model import Sequential
from src.nn.optim import Adam
from src.nn.train import fit


def _model():
    rng = np.random.default_rng(SEED)
    return Sequential([FullyConnected(6, 16, rng), BatchNorm1d(16), ReLU(), FullyConnected(16, 3, rng)])


def test_state_dict_roundtrip_includes_bn_stats():
    x = np.random.default_rng(SEED).normal(size=(20, 6))
    model = _model()
    model.forward(x)
    state = model.state_dict()
    model.eval()
    expected = model.forward(x)

    other = _model()
    other.load_state_dict(state)
    other.eval()
    assert np.array_equal(other.forward(x), expected)


def test_fit_restores_best_epoch():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(120, 6))
    y = np.argmax(x[:, :3], axis=1)
    model = _model()
    res = fit(model, Adam(model.params(), 1e-2), x[:80], y[:80], x[80:], y[80:], epochs=8, batch_size=16, verbose=False)
    assert len(res.hist["va_acc"]) == 8
    assert res.best_val_acc == max(res.hist["va_acc"]) == res.hist["va_acc"][res.best_epoch - 1]
    assert model.evaluate(x[80:], y[80:])[1] == res.best_val_acc
