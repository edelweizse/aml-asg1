import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..config import SEED
from .model import Sequential
from .optim import CosineAnnealingLR, Optimizer

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]


@dataclass
class FitResult:
    model: Sequential
    best_val_acc: float = -1.0
    best_epoch: int = 0
    time_s: float = 0.0
    epoch_times: list[float] = field(default_factory=list)
    hist: dict[str, list[float]] = field(
        default_factory=lambda: {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}
    )


def fit(
    model: Sequential,
    optimizer: Optimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int = 128,
    min_lr: float = 1e-4,
    reg: float = 0.0,
    augment: Augment | None = None,
    seed: int = SEED,
    name: str = "",
    verbose: bool = True,
) -> FitResult:
    """Mini-batch training with cosine LR; restores the best-val-accuracy epoch."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    scheduler = CosineAnnealingLR(optimizer, epochs, min_lr)
    res = FitResult(model)
    best_state = model.state_dict()
    n = len(X_train)

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n)
        loss_sum, correct = 0.0, 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            if augment is not None:
                xb = augment(xb, rng)
            loss, logits = model.compute_loss_and_grads(xb, yb, reg_strength=reg)
            optimizer.step()
            loss_sum += loss * len(idx)
            correct += int(np.sum(np.argmax(logits, axis=1) == yb))

        va_loss, va_acc = model.evaluate(X_val, y_val)
        tr_loss, tr_acc = loss_sum / n, correct / n
        for key, value in zip(res.hist, (tr_loss, tr_acc, va_loss, va_acc), strict=True):
            res.hist[key].append(value)
        res.epoch_times.append(time.perf_counter() - ep_t0)

        if va_acc > res.best_val_acc:
            res.best_val_acc, res.best_epoch = va_acc, ep
            best_state = model.state_dict()
        scheduler.step()
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(
                f"[{name}] ep {ep:02d}/{epochs} ({res.epoch_times[-1]:.1f}s) | "
                f"tr_acc={tr_acc:.4f} | va_acc={va_acc:.4f} | lr={optimizer.lr:.2e}"
            )

    model.load_state_dict(best_state)
    res.time_s = time.perf_counter() - t0
    return res
