import numpy as np

from src.b4 import (
    build_relu_mlp,
    compute_region_affine,
    count_linear_regions,
    shallow_zaslavsky_bound,
)
from src.config import SEED


def test_analytical_affine_map_matches_relu_mlp_exact():
    model = build_relu_mlp([16, 16], seed=SEED)
    xs = np.linspace(-2.0, 2.0, 40)
    xx, yy = np.meshgrid(xs, xs)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    _, region_ids, _, _, unique_bits = count_linear_regions(model, pts)
    rid = int(np.argmax(np.bincount(region_ids)))
    sub = pts[region_ids == rid]
    A, c = compute_region_affine(model, unique_bits[rid])

    assert np.max(np.abs((sub @ A.T + c) - model.forward(sub))) < 1e-12


def test_shallow_region_count_respects_zaslavsky_bound():
    model = build_relu_mlp([8], seed=SEED)
    xs = np.linspace(-3.0, 3.0, 60)
    xx, yy = np.meshgrid(xs, xs)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    n_reg, *_ = count_linear_regions(model, pts)
    assert 1 <= n_reg <= shallow_zaslavsky_bound(8, in_dim=2)
