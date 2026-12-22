import numpy as np
import pytest

from src.nn.gradcheck import check_layer_grads, check_model_grads, numerical_grad, rel_err
from src.nn.layers import FullyConnected, ReLU
from src.nn.model import Sequential
from src.nn.param import Param


def test_param_accums_and_zeros_in_place():
    p = Param(np.array([1.0, 2.0]))
    grad_ref = p.grad
    p.grad += np.array([0.5, -0.5])
    assert np.allclose(p.grad, [0.5, -0.5])
    p.zero_grad()
    assert np.all(p.grad == 0.0)
    assert p.grad is grad_ref  # ensure zero_grad does not create a new array


def test_numercal_grad_on_coupled_qudr_and_no_mut():
    # f(x) = x0*x1 + 2*x1^2 + x2*x0
    x = np.array([1.5, -2.0, 0.7], dtype=np.float64)
    x_orig = x.copy()

    def f() -> float:
        return float(x[0] * x[1] + 2 * x[1] ** 2 + x[2] * x[0])

    analytic = np.array([x[1] + x[2], x[0] + 4 * x[1], x[0]], dtype=np.float64)
    numeric = numerical_grad(f, x, eps=1e-5)

    assert np.array_equal(x, x_orig), "numerical_grad should not mutate input"
    rel, _ = rel_err(analytic, numeric)
    assert rel < 1e-9


class _NaNBackward(ReLU):
    def backward(self, dout):
        return super().backward(dout) * np.nan


def test_gradcheck_rejects_nan_grads():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 5))
    with pytest.raises(AssertionError):
        check_layer_grads(_NaNBackward(), x, rng=rng)
    model = Sequential([FullyConnected(5, 4, rng), _NaNBackward(), FullyConnected(4, 3, rng)])
    with pytest.raises(AssertionError):
        check_model_grads(model, x, rng.integers(0, 3, size=(6,)))
