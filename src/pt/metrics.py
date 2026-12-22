from typing import Any

import numpy as np

from ..config import GTSRB_CLASS_NAMES, NUM_CLASSES


def compute_cm(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def eval_imbalance_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train_counts: np.ndarray,
    weakest_classes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Overall, balanced and per-class recall.

    To compare models, choose weakest_classes on validation data: classes picked as the worst on
    the evaluated set itself improve under any other model (regression to the mean).
    """
    cm = compute_cm(y_true, y_pred)
    per_class_recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    rarest_5 = np.argsort(y_train_counts, kind="stable")[:5]
    weakest_5 = (
        np.argsort(per_class_recall, kind="stable")[:5]
        if weakest_classes is None
        else np.asarray(weakest_classes, dtype=np.int64)
    )
    return {
        "overall_acc": float(np.mean(y_true == y_pred)),
        "balanced_acc": float(np.mean(per_class_recall)),
        "per_class_recall": per_class_recall,
        "rarest_5_classes": rarest_5,
        "rarest_5_recall_mean": float(np.mean(per_class_recall[rarest_5])),
        "rarest_5_recalls": {int(c): float(per_class_recall[c]) for c in rarest_5},
        "weakest_5_classes": weakest_5,
        "weakest_5_recall_mean": float(np.mean(per_class_recall[weakest_5])),
        "weakest_5_recalls": {int(c): float(per_class_recall[c]) for c in weakest_5},
        "overlap_rarest_weakest": sorted(set(rarest_5.tolist()) & set(weakest_5.tolist())),
    }


def adjust_logits(logits: np.ndarray, y_train: np.ndarray, tau: float) -> np.ndarray:
    """Menon et al. post-hoc logit adjustment: logits - tau * log(train class prior)."""
    priors = np.bincount(y_train, minlength=NUM_CLASSES) / len(y_train)
    return logits - tau * np.log(priors + 1e-12)


def tune_logit_adjustment_tau(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    y_train: np.ndarray,
    taus: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0),
) -> tuple[float, list[tuple[float, float, float]]]:
    """Tune the logit adjustment tau on the val set for balanced accuracy."""
    best_tau, best_bal = 0.0, -1.0
    table: list[tuple[float, float, float]] = []
    for tau in taus:
        preds = np.argmax(adjust_logits(val_logits, y_train, tau), axis=1)
        cm = compute_cm(y_val, preds)
        acc = float(np.mean(preds == y_val))
        bal = float(np.mean(np.diag(cm) / np.maximum(cm.sum(axis=1), 1)))
        table.append((tau, acc, bal))
        if bal > best_bal:
            best_bal, best_tau = bal, tau
    return best_tau, table


def get_top_confs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 2,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    cm = compute_cm(y_true, y_pred)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    top_pairs: list[dict[str, Any]] = []
    for flat_idx in np.argsort(cm_off.ravel())[::-1][:top_k]:
        t_cls, p_cls = divmod(int(flat_idx), NUM_CLASSES)
        top_pairs.append(
            {
                "true_class": t_cls,
                "true_name": GTSRB_CLASS_NAMES[t_cls],
                "pred_class": p_cls,
                "pred_name": GTSRB_CLASS_NAMES[p_cls],
                "count": int(cm_off[t_cls, p_cls]),
                "indices": np.where((y_true == t_cls) & (y_pred == p_cls))[0],
            }
        )
    return cm, top_pairs
