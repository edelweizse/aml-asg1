from typing import Iterable
import numpy as np

from .param import Param

def softmax_with_cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean cross-entropy loss and gradient dL/d(logits) of shape (N, C).

    Args:
        logits: Unnormalised scores of shape (N, C).
        targets: Integer ground-truth class indices of shape (N,).
    """
    n = logits.shape[0]
    targets = np.asarray(targets, dtype=np.int64)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    loss = -np.mean(log_probs[np.arange(n), targets])
    probs = np.exp(log_probs)

    dlogits = probs.copy()
    dlogits[np.arange(n), targets] -= 1.0
    dlogits /= n
    return loss, dlogits

def l2_regularization(
    params: Iterable[Param],
    reg_strength: float
) -> float:
    """L2 regularization loss and gradient for a list of parameters.

    Args:
        params: Iterable of Param objects.
        reg_strength: Regularization strength (lambda).
    """
    if reg_strength <= 0.0:
        return 0.0

    reg_loss = 0.0
    for p in params:
        reg_loss += 0.5 * reg_strength * float(np.sum(p.value ** 2))
        p.grad += reg_strength * p.value
    return reg_loss