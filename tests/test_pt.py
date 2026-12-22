import numpy as np
import torch

from src.config import SEED
from src.pt import GTSRBResNet, SimpleCNN, STNMultiScaleNet, predict_logits, train_model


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
