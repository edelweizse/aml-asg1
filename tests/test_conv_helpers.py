import numpy as np
import torch
import torch.nn.functional as F

from src.config import SEED
from src.nn.gradcheck import check_layer_grads, check_model_grads
from src.nn.layers import BatchNorm2d, Conv2d, Flatten, FullyConnected, MaxPool2d, ReLU
from src.nn.model import Sequential


def test_maxpool2d_non_overlap_and_overlap_gradcheck():
    rng = np.random.default_rng(SEED)
    # Non-overlapping 2x2 stride 2
    x1 = rng.normal(size=(2, 3, 6, 6))
    res1 = check_layer_grads(MaxPool2d(2, 2), x1, rng=rng)
    assert res1["input"][0] < 1e-5

    # Overlapping 3x3 stride 2
    x2 = rng.normal(size=(2, 3, 7, 7))
    res2 = check_layer_grads(MaxPool2d(3, 2), x2, rng=rng)
    assert res2["input"][0] < 1e-5


def test_maxpool2d_matches_torch():
    rng = np.random.default_rng(SEED)
    x_np = rng.normal(size=(3, 4, 8, 8)).astype(np.float64)
    for k, s in [(2, 2), (3, 2)]:
        pool = MaxPool2d(k, s)
        out_np = pool.forward(x_np)
        dout = rng.normal(size=out_np.shape)
        dx_np = pool.backward(dout)

        x_t = torch.tensor(x_np, requires_grad=True)
        out_t = F.max_pool2d(x_t, kernel_size=k, stride=s)
        out_t.backward(torch.tensor(dout))

        assert x_t.grad is not None
        assert np.max(np.abs(out_np - out_t.detach().numpy())) < 1e-12
        assert np.max(np.abs(dx_np - x_t.grad.detach().numpy())) < 1e-12


def test_batchnorm2d_tr_ev_gradcheck():
    rng = np.random.default_rng(SEED)
    bn = BatchNorm2d(4, dtype=np.float64)
    bn.gamma.value = rng.normal(1.0, 0.2, size=(4,))
    x = rng.normal(size=(3, 4, 5, 5))

    bn.train()
    res_tr = check_layer_grads(bn, x, rng=rng)
    assert all(rel < 1e-5 for rel, _ in res_tr.values())

    bn.forward(x)
    bn.eval()
    res_ev = check_layer_grads(bn, x, rng=rng)
    assert all(rel < 1e-5 for rel, _ in res_ev.values())


def test_flatten_and_mini_cnn_model_gradcheck():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(2, 3, 8, 8))
    y = rng.integers(0, 4, size=(2,))

    res_f = check_layer_grads(Flatten(), x, rng=rng)
    assert res_f["input"][0] < 1e-5

    cnn = Sequential(
        [
            Conv2d(3, 4, 3, 1, 1, rng, np.float64),
            BatchNorm2d(4, dtype=np.float64),
            ReLU(),
            MaxPool2d(2, 2),
            Flatten(),
            FullyConnected(4**3, 4, rng=rng, dtype=np.float64),
        ]
    )
    res_m = check_model_grads(cnn, x, y, reg_strength=1e-2)
    assert all(rel < 1e-5 for rel, _ in res_m.values())
