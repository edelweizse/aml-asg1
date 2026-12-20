from typing import Callable
import numpy as np

from .layers.base import Layer

def rel_err(
    analytic: np.ndarray,
    numeric: np.ndarray,
    zero_tol: float = 1e-7
) -> tuple[float, float]:
    """Max rel err over entries >- zero_tol + max abs err."""
    abs_diff = np.abs(analytic - numeric)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    denom = np.maximum(np.abs(analytic), np.abs(numeric))
    significant = denom >= zero_tol
    max_rel = float(np.max(abs_diff[significant] / denom[significant])) if np.any(significant) else 0.0
    return max_rel, max_abs

def numerical_grad(
    f: Callable[[], float],
    array: np.ndarray,
    eps: float = 1e-5
) -> np.ndarray:
    """Central diff (f(x+eps) - f(x-eps)) / (2*eps)"""
    grad = np.zeros_like(array, dtype=np.float64)
    it = np.nditer(array, flags=['multi_index'], op_flags=['readwrite'])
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

def _snapshot_bn(layers):
    return [(l.running_mean.copy(), l.running_var.copy()) if hasattr(l, 'running_mean') else None for l in layers]

def _restore_bn(layers, snaps):
    for l, s in zip(layers, snaps):
        if s is not None:
            l.running_mean[:] = s[0]
            l.running_var[:] = s[1]

def check_layer_grads(
    layer: Layer,
    x: np.ndarray,
    eps: float = 1e-5,
    tol: float = 1e-5,
    rng: np.random.Generator | None = None
) -> dict[str, tuple[float, float]]:
    """Grad check layer wrt input and params"""
    rng = rng if rng is not None else np.random.default_rng(0)
    x = x.astype(np.float64, copy=True)
    for p in layer.params().values():
        p.zero_grad()

    bn_snap = _snapshot_bn([layer])
    out = layer.forward(x)
    dout = rng.normal(size=out.shape)
    dx_analytic = layer.backward(dout)
    param_grads_analytic = {k: p.grad.copy() for k, p in layer.params().items()}
    _restore_bn([layer], bn_snap)

    def scalar_loss() -> float:
        _restore_bn([layer], bn_snap)
        val = float(np.sum(layer.forward(x) * dout))
        _restore_bn([layer], bn_snap)
        return val

    results: dict[str, tuple[float, float]] = {}

    results['input'] = rel_err(dx_analytic, numerical_grad(scalar_loss, x, eps))
    for pname, param in layer.params().items():
        results[pname] = rel_err(param_grads_analytic[pname], numerical_grad(scalar_loss, param.value, eps))

    for name, (rel, abs) in results.items():
        if rel >= tol:
            raise AssertionError(
                f"Grad check failed for {layer.__class__.__name__}.{name}:"
                f"rel={rel:.2e}, abs={abs:.2e} (tol={tol:.2e})"
            )
    return results
            