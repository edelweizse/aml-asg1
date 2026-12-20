import numpy as np

from src.config import SEED
from src.nn.layers.fc import FullyConnected
from src.nn.gradcheck import check_layer_grads

def test_fc_forward_exact():
    fc = FullyConnected(2, 2, rng=np.random.default_rng(SEED))
    fc.W.value[:] = [[1.0, 2.0], [3.0, 4.0]]
    fc.b.value[:] = [0.5, -0.5]

    x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    out = fc.forward(x)
    assert out.shape == (3, 2)
    assert np.allclose(out, x @ fc.W.value + fc.b.value)

def test_fc_acc_grads_until_zero():
    rng = np.random.default_rng(SEED)
    fc = FullyConnected(4, 3, rng=rng, dtype=np.float64)
    x = rng.normal(size=(5, 4))
    dout = rng.normal(size=(5, 3))

    fc.forward(x)
    fc.backward(dout)
    dW1 = fc.W.grad.copy()
    db1 = fc.b.grad.copy()

    fc.backward(dout)
    assert np.allclose(fc.W.grad, 2.0 * dW1)
    assert np.allclose(fc.b.grad, 2.0 * db1)

def test_fc_gradcheck():
    rng = np.random.default_rng(SEED)
    fc = FullyConnected(8, 5, rng=rng, dtype=np.float64)
    x = rng.normal(size=(5, 8))
    res = check_layer_grads(fc, x, rng=rng)
    for name, (rel, _) in res.items():
        assert rel < 1e-5, f"FC.{name} failed: rel={rel:.2e}"

def test_fc_weight_params_exc_bias():
    fc = FullyConnected(4, 3)
    assert fc.weight_params() == {'W': fc.W}
