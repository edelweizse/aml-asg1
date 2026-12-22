# AML Assignment 1: Neural networks from scratch on GTSRB

Traffic sign classification on [GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html) (43 classes), starting from a NumPy-only MLP and CNN and moving to PyTorch, plus a study of linear regions in ReLU networks. Everything is run and discussed in [`main.ipynb`](main.ipynb).

## Results

| Part | Model | Val | Test | Target |
| :--- | :--- | :---: | :---: | :---: |
| B1 | NumPy MLP, 2 × 110 hidden | 88.39% | **85.84%** | ≥ 82% |
| B2 | NumPy CNN, 32-64-128 + FC256 | 96.38% | **96.42%** | ≥ 92% |
| B3 | PyTorch STN multi-scale net, TTA | 99.34% | **99.27%** | > 98.84% (human) |
| B3 | STN multi-scale + ResNet ensemble, TTA | 99.62% | **99.31%** | > 98.84% (human) |
| B3 | STN multi-scale, class-weighted loss, TTA, 3 seeds | — | **99.60 ± 0.06%** | — |

Without class weighting, the STN multi-scale net scores 99.40 ± 0.12% on test over the same three seeds. Part C of the notebook has the full conclusions, limitations and bugs found.

## Setup

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The first call to `load_gtsrb()` downloads GTSRB into `data/` and caches a resized 32×32 copy.

## Running

```bash
uv run pytest              # tests, a few seconds
uv run ruff check .        # lint
uv run jupyter lab main.ipynb
```

The notebook has three parts that can each run in a fresh kernel. Times are from an Apple Silicon Mac using MPS for B3; CUDA and CPU also work.

| Part | Contents | Time |
| :--- | :--- | :--- |
| B1 + B2 | NumPy MLP and CNN | ~10 min |
| B3 | PyTorch models and class imbalance study (10 training runs) | ~40 min |
| B4 | Linear regions on `make_moons` | a few seconds |

Each run appends to `exps.csv`, and B3 saves its best weights to `results/` (not in git).

## Layout

```
main.ipynb        experiments, figures and write-up
exps.csv          log of all training runs
src/
  config.py       variant parameters, seed, paths
  data.py         GTSRB loading, caching, preprocessing
  splits.py       track-level and random train/val splits
  augment.py      NumPy augmentation (B2)
  exp_log.py      experiment logging
  b4.py           linear region counting and affine maps
  nn/             NumPy framework: layers, losses, optimizers, training, gradcheck
  pt/             PyTorch: models, augmentation, training, metrics, NumPy parity check
tests/            unit tests, gradient checks and PyTorch parity tests
```

## Notes

- **Validation is split by track.** GTSRB has 30 near-identical frames per physical sign, and a random split inflates MLP validation accuracy by 10.81 pp.
- **Seed:** 3041, from the assignment variant (`src/config.py`). B1, B2 and B4 reproduced exactly when re-run on the same machine. B3 results can differ slightly between devices.
- **`exps.csv` keeps old runs.** B3 rows from before 2026-12-22 21:46 were made before weight initialisation was seeded, and B4 rows from before then list training accuracy as `val_acc`. Use the later rows.
