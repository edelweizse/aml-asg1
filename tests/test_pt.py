import numpy as np
import torch

from src.config import SEED
from src.pt import (
    GTSRBResNet,
    SimpleCNN,
    STNMultiScaleNet,
    adjust_logits,
    eval_imbalance_metrics,
    get_top_confs,
    gpu_augment_batch,
    predict_logits,
    train_model,
    tune_logit_adjustment_tau,
)


def test_train_model_seeds_weight_init():
    rng = np.random.default_rng(SEED)
    x = rng.integers(0, 256, size=(64, 32, 32, 3), dtype=np.uint8)
    y = rng.integers(0, 43, size=(64,))
    logits = []
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)  # RNG state left over from earlier work must not matter
        res = train_model(
            SimpleCNN, x, y, x, y, "t", "t", epochs=1, batch_size=32, log_csv=False, save_ckpt=False, verbose=False
        )
        logits.append(predict_logits(res.model, x, (0.5,) * 3, (0.2,) * 3))
    assert np.allclose(logits[0], logits[1], atol=1e-4)


def test_predict_logits_uses_model_device():
    x = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    for model in (SimpleCNN(), STNMultiScaleNet(), STNMultiScaleNet(use_stn=False), GTSRBResNet()):
        assert predict_logits(model, x, (0.5,) * 3, (0.2,) * 3, batch_size=2, use_tta=True).shape == (5, 43)


def test_gpu_augment_range_and_erases_up_to_border():
    torch.manual_seed(SEED)
    x = torch.rand(8, 3, 32, 32)
    out = gpu_augment_batch(x, strong=True)
    assert out.shape == x.shape and out.min() >= 0.0 and out.max() <= 1.0

    # Horizontal ramp: only an erased box makes neighbouring pixels in the last row exactly equal
    ramp = torch.linspace(0.3, 0.6, 32).expand(4000, 3, 32, 32).clone()
    last_row = gpu_augment_batch(ramp, strong=True)[:, 0, -1, 14:18]
    assert (last_row.diff(dim=1) == 0).any()


def test_imbalance_metrics_and_confusions():
    y_true = np.arange(43).repeat(4)
    y_pred = y_true.copy()
    y_pred[:3] = 7  # class 0: recall 0.25
    m = eval_imbalance_metrics(y_true, y_pred, np.arange(43) + 1)
    assert m["weakest_5_classes"][0] == 0
    assert np.isclose(m["balanced_acc"], (42 + 0.25) / 43)
    assert m["rarest_5_classes"].tolist() == [0, 1, 2, 3, 4]
    _, pairs = get_top_confs(y_true, y_pred, top_k=1)
    assert (pairs[0]["true_class"], pairs[0]["pred_class"], pairs[0]["count"]) == (0, 7, 3)


def test_logit_adjustment_favours_rare_class():
    y_train = np.concatenate([np.arange(43), np.zeros(1000, dtype=np.int64)])
    logits = np.zeros((1, 43))
    logits[0, 0], logits[0, 1] = 1.0, 0.9
    assert adjust_logits(logits, y_train, 0.0).argmax() == 0
    assert adjust_logits(logits, y_train, 1.0).argmax() != 0
    best_tau, table = tune_logit_adjustment_tau(logits, np.array([0]), y_train, taus=(0.0, 1.0))
    assert best_tau == 0.0 and len(table) == 2
