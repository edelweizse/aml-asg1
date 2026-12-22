import numpy as np

from src.b4 import (
    build_relu_mlp,
    compute_region_affine,
    count_linear_regions,
    count_shallow_regions_exact,
    run_exps,
    shallow_zaslavsky_bound,
)
from src.config import SEED


def test_analytical_affine_map_matches_relu_mlp_exact():
    model = build_relu_mlp([16, 16], seed=SEED)
    xs = np.linspace(-2.0, 2.0, 40)
    xx, yy = np.meshgrid(xs, xs)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    _, region_ids, _, unique_bits = count_linear_regions(model, pts)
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


def test_exact_region_count_on_known_lines():
    model = build_relu_mlp([3], seed=SEED)
    # x=0, y=0, x+y=1: general position -> 7 regions
    model.layers[0].W.value[:] = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    model.layers[0].b.value[:] = [0.0, 0.0, -1.0]
    assert count_shallow_regions_exact(model, (-3.0, 3.0), (-3.0, 3.0)) == (7, 3)
    # small box off the crossings: only x=0 passes through
    assert count_shallow_regions_exact(model, (-0.1, 0.1), (0.2, 0.4)) == (2, 1)


def test_run_exps_short_training_and_exact_bounds_grid():
    _, _, results = run_exps(grid_res=60, total_epochs=6, log_csv=False)
    for r in results:
        assert r.epoch_snapshots == [0, 1, 5, 6]
        assert len(r.region_counts) == len(r.train_accs) == 4
        if r.exact_counts is not None:
            bound = shallow_zaslavsky_bound(r.hidden_dims[0])
            assert all(g <= e <= bound for g, e in zip(r.region_counts, r.exact_counts, strict=True))
            assert r.exact_counts[0] == 2 * r.hidden_dims[0]  # zero bias: all lines through the origin
