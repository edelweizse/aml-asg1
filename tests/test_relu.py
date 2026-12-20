import numpy as np
from src.config import SEED
from src.nn.layers.relu import ReLU
from src.nn.gradcheck import check_layer_grads

def test_relu_fw_and_bw_mask():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 1.0]])
    out = relu.forward(x)
    assert np.allclose(out, [[0.0, 0.0, 1.0]])
    dx = relu.backward(np.array([[10.0, 20.0, 30.0]]))
    assert np.allclose(dx, [[0.0, 0.0, 30.0]])

def test_relu_gradcheck():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(5, 8))
    x = x + 0.3 * np.where(x >= 0, 1.0, -1.0)  # avoid exact zeros
    results = check_layer_grads(ReLU(), x, rng=rng)
    assert results['input'][0] < 1e-5
    