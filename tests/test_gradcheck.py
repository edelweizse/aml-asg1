import numpy as np

from src.nn.gradcheck import numerical_grad, rel_err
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
