import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HIDDEN_SIZE, NUM_CLASSES, SEED
from .nn.layers import BatchNorm1d as NPBatchNorm1d
from .nn.layers import Dropout as NPDropout
from .nn.layers import FullyConnected as NPFullyConnected
from .nn.layers import ReLU as NPReLU
from .nn.model import Sequential as NPSequential

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def seed_everything(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class TorchB1MLP(nn.Module):
    """Exact PyTorch replica of B1: FC(H)->BN->ReLU->Dropout->FC(H)->BN->ReLU->FC(N)."""
    def __init__(
            self,
            in_dim: int = 3*32*32,
            hidden_dim: int = HIDDEN_SIZE,
            num_classes: int = NUM_CLASSES,
            dropout_p: float = 0.2
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim, eps=1e-5, momentum=0.1)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim, eps=1e-5, momentum=0.1)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = float(dropout_p)

    def forward(
            self,
            x: torch.Tensor,
            dropout_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = F.relu(self.bn1(self.fc1(x)))
        if self.training and self.dropout_p > 0.0:
            if dropout_mask is not None:
                h = h * dropout_mask / (1.0 - self.dropout_p)
            else:
                h = F.dropout(h, p=self.dropout_p, training=True)
        h = F.relu(self.bn2(self.fc2(h)))
        return self.fc3(h)

def verify_b1_numpy_vs_pytorch(
        seed: int = SEED,
        in_dim: int = 3*32*32,
        hidden_dim: int = HIDDEN_SIZE,
        num_classes: int = NUM_CLASSES,
        batch_size: int = 16,
        dropout_p: float = 0.2,
        reg_strength: float = 1e-3
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    fc1_np = NPFullyConnected(in_dim, hidden_dim, rng=rng, dtype=np.float64)
    bn1_np = NPBatchNorm1d(hidden_dim, dtype=np.float64)
    drop_np = NPDropout(dropout_p)
    fc2_np = NPFullyConnected(hidden_dim, hidden_dim, rng=rng, dtype=np.float64)
    bn2_np = NPBatchNorm1d(hidden_dim, dtype=np.float64)
    fc3_np = NPFullyConnected(hidden_dim, num_classes, rng=rng, dtype=np.float64)

    for bn in (bn1_np, bn2_np):
        bn.gamma.value = rng.normal(1.0, 0.2, size=bn.gamma.value.shape)
        bn.beta.value = rng.normal(0.0, 0.2, size=bn.beta.value.shape)

    np_model = NPSequential([fc1_np, bn1_np, NPReLU(), drop_np, fc2_np, bn2_np, NPReLU(), fc3_np])

    x_np = rng.normal(size=(batch_size, in_dim)).astype(np.float64)
    y_np = rng.integers(0, num_classes, size=(batch_size,), dtype=np.int64)
    fixed_mask = (rng.random((batch_size, hidden_dim)) >= dropout_p).astype(np.float64)
    drop_np.fixed_mask = fixed_mask

    np_model.train()
    np_loss, np_logits = np_model.compute_loss_and_grads(x_np, y_np, reg_strength=reg_strength)

    pt_model = TorchB1MLP(in_dim, hidden_dim, num_classes, dropout_p).double()
    pt_model.train()
    with torch.no_grad():
        pt_model.fc1.weight.copy_(torch.tensor(fc1_np.W.value.T))
        pt_model.fc1.bias.copy_(torch.tensor(fc1_np.b.value))
        pt_model.bn1.weight.copy_(torch.tensor(bn1_np.gamma.value))
        pt_model.bn1.bias.copy_(torch.tensor(bn1_np.beta.value))
        pt_model.fc2.weight.copy_(torch.tensor(fc2_np.W.value.T))
        pt_model.fc2.bias.copy_(torch.tensor(fc2_np.b.value))
        pt_model.bn2.weight.copy_(torch.tensor(bn2_np.gamma.value))
        pt_model.bn2.bias.copy_(torch.tensor(bn2_np.beta.value))
        pt_model.fc3.weight.copy_(torch.tensor(fc3_np.W.value.T))
        pt_model.fc3.bias.copy_(torch.tensor(fc3_np.b.value))

    pt_logits = pt_model(torch.from_numpy(x_np), dropout_mask=torch.from_numpy(fixed_mask))
    pt_ce = F.cross_entropy(pt_logits, torch.from_numpy(y_np))
    pt_l2 = 0.5 * reg_strength * (
        pt_model.fc1.weight.pow(2).sum() +
        pt_model.fc2.weight.pow(2).sum() +
        pt_model.fc3.weight.pow(2).sum()
    )
    pt_loss = pt_ce + pt_l2
    pt_loss.backward()

    def _g(t: torch.Tensor | None) -> np.ndarray:
        assert t is not None
        return t.numpy()

    diffs: dict[str, float] = {
        "logits": float(np.max(np.abs(np_logits - pt_logits.detach().numpy()))),
        "loss": float(abs(np_loss - float(pt_loss.item()))),
        "fc1.W.grad": float(np.max(np.abs(fc1_np.W.grad - _g(pt_model.fc1.weight.grad).T))),
        "fc1.b.grad": float(np.max(np.abs(fc1_np.b.grad - _g(pt_model.fc1.bias.grad)))),
        "bn1.gamma.grad": float(np.max(np.abs(bn1_np.gamma.grad - _g(pt_model.bn1.weight.grad)))),
        "bn1.beta.grad": float(np.max(np.abs(bn1_np.beta.grad - _g(pt_model.bn1.bias.grad)))),
        "fc2.W.grad": float(np.max(np.abs(fc2_np.W.grad - _g(pt_model.fc2.weight.grad).T))),
        "fc2.b.grad": float(np.max(np.abs(fc2_np.b.grad - _g(pt_model.fc2.bias.grad)))),
        "bn2.gamma.grad": float(np.max(np.abs(bn2_np.gamma.grad - _g(pt_model.bn2.weight.grad)))),
        "bn2.beta.grad": float(np.max(np.abs(bn2_np.beta.grad - _g(pt_model.bn2.bias.grad)))),
        "fc3.W.grad": float(np.max(np.abs(fc3_np.W.grad - _g(pt_model.fc3.weight.grad).T))),
        "fc3.b.grad": float(np.max(np.abs(fc3_np.b.grad - _g(pt_model.fc3.bias.grad)))),
    }
    for k, v in diffs.items():
        assert v < 1e-6, f"Mismatch in {k}: {v:.3e}"
    return diffs