import numpy as np

from src.config import SEED
from src.nn.param import Param
from src.nn.losses import softmax_with_cross_entropy, l2_regularization
from src.nn.gradcheck import numerical_grad, rel_err

def test_softmax_ce_gradcheck():
    rng = np.random.default_rng(SEED)
    logits = rng.normal(size=(8, 7))
    targets = rng.integers(0, 7, size=(8,))

    _, dlogits = softmax_with_cross_entropy(logits, targets)
    num_dlogits = numerical_grad(
        lambda: softmax_with_cross_entropy(logits, targets)[0], logits
    )
    rel, _ = rel_err(dlogits, num_dlogits)
    assert rel < 1e-5

def test_softmax_ce_num_stability():
    rng = np.random.default_rng(SEED)
    logits = rng.normal(size=(8, 2)) * 1000.0
    targets = rng.integers(0, 2, size=(8,))

    loss, dlogits = softmax_with_cross_entropy(logits, targets)
    assert np.isfinite(loss)
    assert np.all(np.isfinite(dlogits))

    loss_ref, dlogits_ref = softmax_with_cross_entropy(logits - np.max(logits, axis=1, keepdims=True), targets)
    assert np.isclose(loss, loss_ref, atol=1e-12)
    assert np.allclose(dlogits, dlogits_ref, atol=1e-12)

def test_l2_regularization_gradcheck():
    rng = np.random.default_rng(SEED)
    p = Param(rng.normal(size=(5, 3)))
    reg_strength = 1e-3

    p.zero_grad()
    l2_regularization([p], reg_strength)
    analytic_grad = p.grad.copy()

    def loss_only() -> float:
        p.zero_grad()
        return 0.5 * reg_strength * float(np.sum(p.value ** 2))

    numeric = numerical_grad(loss_only, p.value)
    rel, _ = rel_err(analytic_grad, numeric)
    assert rel < 1e-5