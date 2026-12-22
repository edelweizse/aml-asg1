from collections.abc import Callable

import numpy as np

from .layers.base import Layer
from .losses import softmax_with_cross_entropy
from .model import Sequential


def rel_err(analytic: np.ndarray, numeric: np.ndarray, zero_tol: float = 1e-7) -> tuple[float, float]:
    """Max rel err over entries >= zero_tol + max abs err. Non-finite grads give inf, never a pass."""
    if not (np.all(np.isfinite(analytic)) and np.all(np.isfinite(numeric))):
        return float("inf"), float("inf")
    abs_diff = np.abs(analytic - numeric)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    denom = np.maximum(np.abs(analytic), np.abs(numeric))
    significant = denom >= zero_tol
    max_rel = float(np.max(abs_diff[significant] / denom[significant])) if np.any(significant) else 0.0
    return max_rel, max_abs


def numerical_grad(f: Callable[[], float], array: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central diff (f(x+eps) - f(x-eps)) / (2*eps)"""
    grad = np.zeros_like(array, dtype=np.float64)
    it = np.nditer(array, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(array[idx])
        array[idx] = orig + eps
        fx_plus = f()
        array[idx] = orig - eps
        fx_minus = f()
        grad[idx] = (fx_plus - fx_minus) / (2 * eps)
        array[idx] = orig
        it.iternext()
    return grad


def check_layer_grads(
    layer: Layer, x: np.ndarray, eps: float = 1e-5, tol: float = 1e-5, rng: np.random.Generator | None = None
) -> dict[str, tuple[float, float]]:
    """Grad check layer wrt input and params"""
    rng = rng if rng is not None else np.random.default_rng(0)
    x = x.astype(np.float64, copy=True)
    model = Sequential([layer])
    model.zero_grad()
    state = model.state_dict()  # forward() updates BatchNorm running stats
    out = layer.forward(x)
    dout = rng.normal(size=out.shape)
    dx_analytic = layer.backward(dout)
    param_grads_analytic = {k: p.grad.copy() for k, p in layer.params().items()}

    def scalar_loss() -> float:
        return float(np.sum(layer.forward(x) * dout))

    results: dict[str, tuple[float, float]] = {}

    results["input"] = rel_err(dx_analytic, numerical_grad(scalar_loss, x, eps))
    for pname, param in layer.params().items():
        results[pname] = rel_err(param_grads_analytic[pname], numerical_grad(scalar_loss, param.value, eps))
    model.load_state_dict(state)

    for name, (rel, abs_err) in results.items():
        if rel >= tol:
            raise AssertionError(
                f"Grad check failed for {layer.__class__.__name__}.{name}: "
                f"rel={rel:.2e}, abs={abs_err:.2e} (tol={tol:.2e})"
            )
    return results


def check_model_grads(
    model: Sequential, x: np.ndarray, y: np.ndarray, reg_strength: float = 0.0, eps: float = 1e-5, tol: float = 1e-5
) -> dict[str, tuple[float, float]]:
    x = x.astype(np.float64, copy=True)
    state = model.state_dict()  # forward() updates BatchNorm running stats

    model.compute_loss_and_grads(x, y, reg_strength)
    analytic_grads = {name: p.grad.copy() for name, p in model.named_params().items()}

    def loss_only() -> float:
        logits = model.forward(x)
        ce_loss, _ = softmax_with_cross_entropy(logits, y)
        reg_loss = 0.0
        if reg_strength > 0.0:
            for wp in model.weight_params():
                reg_loss += 0.5 * reg_strength * float(np.sum(wp.value**2))
        return float(ce_loss + reg_loss)

    results: dict[str, tuple[float, float]] = {}
    for name, param in model.named_params().items():
        results[name] = rel_err(analytic_grads[name], numerical_grad(loss_only, param.value, eps))
    model.load_state_dict(state)

    for name, (rel, abs_err) in results.items():
        if rel >= tol:
            raise AssertionError(f"Model gradcheck failed for {name}: rel={rel:.2e}, abs={abs_err:.2e}")
    return results
