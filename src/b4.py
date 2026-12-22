import time
from dataclasses import dataclass
from math import comb
from typing import Any

import numpy as np
from sklearn.datasets import make_moons

from .config import SEED
from .exp_log import log_exp
from .nn.layers import FullyConnected, Layer, ReLU
from .nn.model import Sequential
from .nn.optim import Adam


@dataclass
class ModelResult:
    name: str
    hidden_dims: list[int]
    model: Sequential
    epoch_snapshots: list[int]
    region_counts: list[int]
    train_accs: list[float]
    final_region_map: np.ndarray
    final_logits_grid: np.ndarray
    final_patterns_bits: np.ndarray
    final_unique_patterns: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    time_s: float


def build_relu_mlp(hidden_dims: list[int], seed: int = SEED, in_dim: int = 2, out_dim: int = 2) -> Sequential:
    rng = np.random.default_rng(seed)
    layers: list[Layer] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(FullyConnected(prev, h, rng, np.float64))
        layers.append(ReLU())
        prev = h
    layers.append(FullyConnected(prev, out_dim, rng, np.float64))
    return Sequential(layers)


def get_act_patterns_and_logits(
    model: Sequential,
    grid_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h = grid_points
    patterns: list[np.ndarray] = []
    for layer in model.layers:
        h = layer.forward(h)
        if isinstance(layer, ReLU):
            patterns.append((h > 0).astype(np.int8))
    return np.concatenate(patterns, axis=1), h


def count_linear_regions(
    model: Sequential, grid_points: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_bits, logits = get_act_patterns_and_logits(model, grid_points)
    packed = np.packbits(all_bits, axis=1)
    _, first_idx, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    unique_bits = all_bits[first_idx]
    return int(unique_bits.shape[0]), inverse, logits, all_bits, unique_bits


def compute_region_affine(model: Sequential, activation_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first_fc = model.layers[0]
    assert isinstance(first_fc, FullyConnected)
    in_dim = first_fc.W.value.shape[0]

    A = np.eye(in_dim, dtype=np.float64)
    c = np.zeros((in_dim,), dtype=np.float64)
    bit_offset = 0

    for idx, layer in enumerate(model.layers):
        if isinstance(layer, FullyConnected):
            W, b = layer.W.value, layer.b.value
            A = W.T @ A
            c = W.T @ c + b
            if idx + 1 < len(model.layers) and isinstance(model.layers[idx + 1], ReLU):
                width = W.shape[1]
                mask = activation_bits[bit_offset : bit_offset + width].astype(np.float64)
                bit_offset += width
                A = mask[:, None] * A
                c = mask * c
    return A, c


def verify_region_affine(
    result: ModelResult,
    min_points: int = 50,
) -> dict[str, Any]:
    region_ids = result.final_region_map.ravel()
    counts = np.bincount(region_ids)
    margin = np.abs(result.final_logits_grid[:, 1] - result.final_logits_grid[:, 0])

    best_region = int(np.argmax(counts))
    best_score = float("inf")
    for rid, cnt in enumerate(counts):
        if cnt >= min_points:
            mean_margin = float(np.mean(margin[region_ids == rid]))
            if mean_margin < best_score:
                best_score, best_region = mean_margin, rid

    grid_points = np.column_stack([result.xx.ravel(), result.yy.ravel()])
    pts = grid_points[region_ids == best_region]
    pattern = result.final_unique_patterns[best_region]

    A, c = compute_region_affine(result.model, pattern)
    max_diff = float(np.max(np.abs((pts @ A.T + c) - result.model.forward(pts))))
    return {
        "model_name": result.name,
        "region_id": best_region,
        "num_grid_points": int(pts.shape[0]),
        "active_neurons": int(np.sum(pattern)),
        "total_neurons": int(pattern.shape[0]),
        "A": A,
        "c": c,
        "max_abs_diff": max_diff,
    }


def shallow_zaslavsky_bound(width: int, in_dim: int = 2) -> int:
    return sum(comb(width, k) for k in range(in_dim + 1))


def run_exps(
    seed: int = SEED,
    grid_res: int = 400,
    total_epochs: int = 200,
    lr: float = 2e-2,
    batch_size: int = 64,
    log_csv: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[ModelResult]]:
    X_raw, y_raw = make_moons(n_samples=1000, noise=0.2, random_state=seed)
    X = X_raw.astype(np.float64)
    y = y_raw.astype(np.int64)

    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, grid_res)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, grid_res)
    xx, yy = np.meshgrid(xs, ys)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    configs = [
        ("1-layer w8", [8]),
        ("1-layer w32", [32]),
        ("1-layer w128", [128]),
        ("2-layer (16, 16)", [16, 16]),
    ]
    snapshot_epochs = [0, 1, 5, 20, total_epochs]

    results: list[ModelResult] = []
    for name, hidden_dims in configs:
        t0 = time.perf_counter()
        model = build_relu_mlp(hidden_dims, seed=seed)
        optim = Adam(model.params(), lr=lr)
        rng = np.random.default_rng(seed)

        region_counts: list[int] = []
        train_accs: list[float] = []

        n_reg, region_ids, logits_grid, all_bits, unique_bits = count_linear_regions(model, grid_points)
        _, acc0 = model.evaluate(X, y)
        region_counts.append(n_reg)
        train_accs.append(acc0)

        for epoch in range(1, total_epochs + 1):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), batch_size):
                idx = perm[s : s + batch_size]
                model.compute_loss_and_grads(X[idx], y[idx], 1e-4)
                optim.step()

            if epoch in snapshot_epochs:
                n_reg, region_ids, logits_grid, all_bits, unique_bits = count_linear_regions(model, grid_points)
                _, acc = model.evaluate(X, y)
                region_counts.append(n_reg)
                train_accs.append(acc)
        elapsed = time.perf_counter() - t0
        if log_csv:
            log_exp(
                "B4",
                f"make_moons_{name}",
                f"ReLU-MLP-{hidden_dims}",
                {"hidden_dims": hidden_dims, "epochs": total_epochs, "lr": lr, "seed": seed},
                val_acc=train_accs[-1],
                time_s=elapsed,
                notes=f"regions@epochs{snapshot_epochs}={region_counts}",
            )
        results.append(
            ModelResult(
                name,
                hidden_dims,
                model,
                list(snapshot_epochs),
                region_counts,
                train_accs,
                region_ids.reshape(grid_res, grid_res),
                logits_grid,
                all_bits,
                unique_bits,
                xx,
                yy,
                elapsed,
            )
        )
    return X, y, results
