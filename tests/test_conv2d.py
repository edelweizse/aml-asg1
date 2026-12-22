import numpy as np
import torch
import torch.nn.functional as F

from src.config import SEED
from src.nn.gradcheck import check_layer_grads
from src.nn.layers import Conv2d


def test_conv2d_gradcheck():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(2, 3, 7, 7))
    for k, s, p in [(3, 1, 1), (3, 2, 1), (5, 2, 2)]:
        res = check_layer_grads(Conv2d(3, 4, k, s, p, rng), x, rng=rng)
        assert all(rel < 1e-5 for rel, _ in res.values())


def test_conv2d_matches_torch():
    rng = np.random.default_rng(SEED)
    x_np = rng.normal(size=(4, 5, 11, 11)).astype(np.float64)
    for k, s, p in [(3, 1, 1), (3, 2, 1), (5, 2, 2)]:
        conv = Conv2d(5, 6, kernel_size=k, stride=s, padding=p, rng=rng, dtype=np.float64)
        out_np = conv.forward(x_np)
        dout = rng.normal(size=out_np.shape)
        dx_np = conv.backward(dout)

        x_t = torch.tensor(x_np, requires_grad=True)
        w_t = torch.tensor(conv.W.value, requires_grad=True)
        b_t = torch.tensor(conv.b.value, requires_grad=True)
        out_t = F.conv2d(x_t, w_t, b_t, stride=s, padding=p)
        out_t.backward(torch.tensor(dout))

        assert x_t.grad is not None and w_t.grad is not None and b_t.grad is not None
        assert np.max(np.abs(out_np - out_t.detach().numpy())) < 1e-6
        assert np.max(np.abs(dx_np - x_t.grad.numpy())) < 1e-6
        assert np.max(np.abs(conv.W.grad - w_t.grad.numpy())) < 1e-6
        assert np.max(np.abs(conv.b.grad - b_t.grad.numpy())) < 1e-6
