import copy
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NUM_CLASSES, RESULTS_DIR, SEED
from ..exp_log import log_exp
from .augment import gpu_augment_batch
from .utils import compute_channel_mean_std, get_device, seed_everything


@dataclass
class PyTorchTrainResult:
    exp: str
    model_name: str
    model: nn.Module
    best_val_acc: float
    best_epoch: int
    time_s: float
    train_losses: list[float]
    train_accs: list[float]
    val_losses: list[float]
    val_accs: list[float]


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    images_hwc: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_size: int = 256,
    use_tta: bool = False,
) -> np.ndarray:
    """Compute logits on (N, 32, 32, 3) uint8 images, optionally with 5-view deterministic TTA."""
    device = next(model.parameters()).device
    model.eval()
    x_all = torch.from_numpy(np.ascontiguousarray(images_hwc.transpose(0, 3, 1, 2)))
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    all_logits: list[np.ndarray] = []
    for s in range(0, x_all.shape[0], batch_size):
        x_raw = x_all[s : s + batch_size].to(device=device, dtype=torch.float32) / 255.0
        xb = (x_raw - mean_t) / std_t
        logits = model(xb)
        if use_tta:
            lsum = logits.clone()
            lsum += model(F.interpolate(xb[:, :, 2:30, 2:30], size=(32, 32), mode="bilinear", align_corners=False))
            lsum += model(
                F.interpolate(
                    F.pad(xb, (2, 2, 2, 2), mode="replicate"), size=(32, 32), mode="bilinear", align_corners=False
                )
            )
            lsum += model((torch.clamp(x_raw * 1.15, 0.0, 1.0) - mean_t) / std_t)
            lsum += model((torch.clamp(x_raw * 0.85, 0.0, 1.0) - mean_t) / std_t)
            logits = lsum / 5.0
        all_logits.append(logits.cpu().numpy())
    return np.concatenate(all_logits, axis=0)


def train_model(
    build_model: Callable[[], nn.Module],
    X_train_hwc: np.ndarray,
    y_train: np.ndarray,
    X_val_hwc: np.ndarray,
    y_val: np.ndarray,
    exp_name: str,
    model_name: str,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    augment: bool = True,
    strong_augment: bool = False,
    label_smoothing: float = 0.0,
    class_weight_power: float = 0.0,
    seed: int = SEED,
    log_csv: bool = True,
    save_ckpt: bool = True,
    verbose: bool = True,
) -> PyTorchTrainResult:
    """Train from scratch on MPS/CUDA/CPU and restore the best validation checkpoint.

    Takes a model factory, not a model, so weight init happens after seeding.
    """
    t0 = time.perf_counter()
    seed_everything(seed)
    device = get_device()
    model = build_model().to(device)

    mean, std = compute_channel_mean_std(X_train_hwc)
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    X_tr_u8 = torch.from_numpy(np.ascontiguousarray(X_train_hwc.transpose(0, 3, 1, 2)))
    y_tr_t = torch.from_numpy(y_train.astype(np.int64))
    X_va_u8 = torch.from_numpy(np.ascontiguousarray(X_val_hwc.transpose(0, 3, 1, 2)))
    y_va_t = torch.from_numpy(y_val.astype(np.int64))

    n_train, n_val = X_tr_u8.shape[0], X_va_u8.shape[0]
    class_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float64)

    class_weights_t: torch.Tensor | None = None
    if class_weight_power > 0.0:
        w = (n_train / (NUM_CLASSES * np.maximum(class_counts, 1.0))) ** class_weight_power
        w = w / w.mean()
        class_weights_t = torch.tensor(w, dtype=torch.float32, device=device)

    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=200.0,
    )

    rng = np.random.default_rng(seed)
    tr_losses: list[float] = []
    tr_accs: list[float] = []
    va_losses: list[float] = []
    va_accs: list[float] = []
    best_acc, best_ep = -1.0, 0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        lsum, corr = 0.0, 0
        for s in range(0, n_train, batch_size):
            idx = order[s : s + batch_size]
            xb = X_tr_u8[idx].to(device, dtype=torch.float32) / 255.0
            yb = y_tr_t[idx].to(device)
            if augment:
                xb = gpu_augment_batch(xb, strong=strong_augment)
            xb = (xb - mean_t) / std_t

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            lsum += float(loss.item()) * xb.size(0)
            corr += int((logits.argmax(dim=1) == yb).sum().item())

        model.eval()
        vlsum, vcorr = 0.0, 0
        with torch.no_grad():
            for s in range(0, n_val, 256):
                xb = (X_va_u8[s : s + 256].to(device, dtype=torch.float32) / 255.0 - mean_t) / std_t
                yb = y_va_t[s : s + 256].to(device)
                logits = model(xb)
                vlsum += float(F.cross_entropy(logits, yb).item()) * xb.size(0)
                vcorr += int((logits.argmax(dim=1) == yb).sum().item())

        tr_loss, tr_acc = lsum / n_train, corr / n_train
        va_loss, va_acc = vlsum / n_val, vcorr / n_val
        tr_losses.append(tr_loss)
        tr_accs.append(tr_acc)
        va_losses.append(va_loss)
        va_accs.append(va_acc)

        if va_acc > best_acc:
            best_acc, best_ep = va_acc, ep
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (ep == 1 or ep % 10 == 0 or ep == epochs):
            print(f"[{exp_name}] ep {ep:2d}/{epochs} | tr_acc={tr_acc:.4f} | va_acc={va_acc:.4f}")

    model.load_state_dict(best_state)
    dt = time.perf_counter() - t0
    if save_ckpt:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, RESULTS_DIR / f"{exp_name}.pt")
    if log_csv:
        log_exp(
            "B3",
            exp_name,
            model_name,
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "wd": weight_decay,
                "aug": augment,
                "strong_aug": strong_augment,
                "ls": label_smoothing,
                "cw_pow": class_weight_power,
                "seed": seed,
            },
            val_acc=best_acc,
            time_s=dt,
            notes=f"best_ep={best_ep}, dev={device.type}",
        )
    return PyTorchTrainResult(
        exp_name,
        model_name,
        model,
        best_acc,
        best_ep,
        dt,
        tr_losses,
        tr_accs,
        va_losses,
        va_accs,
    )
