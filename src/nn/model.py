import numpy as np

from .layers.base import Layer
from .losses import l2_regularization, softmax_with_cross_entropy
from .param import Param


class Sequential:
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        grad = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def compute_loss_and_grads(
        self, x: np.ndarray, y: np.ndarray, reg_strength: float = 0.0
    ) -> tuple[float, np.ndarray]:
        self.zero_grad()
        logits = self.forward(x)
        ce_loss, dlogits = softmax_with_cross_entropy(logits, y)
        self.backward(dlogits)
        reg_loss = l2_regularization(self.weight_params(), reg_strength)
        return ce_loss + reg_loss, logits

    def named_params(self) -> dict[str, Param]:
        out: dict[str, Param] = {}
        for i, layer in enumerate(self.layers):
            for pname, p in layer.params().items():
                out[f"{i}_{layer.__class__.__name__}.{pname}"] = p
        return out

    def named_buffers(self) -> dict[str, np.ndarray]:
        return {
            f"{i}_{layer.__class__.__name__}.{bname}": b
            for i, layer in enumerate(self.layers)
            for bname, b in layer.buffers().items()
        }

    def state_dict(self) -> dict[str, np.ndarray]:
        """Copies of all params and buffers"""
        params = {name: p.value for name, p in self.named_params().items()}
        return {name: arr.copy() for name, arr in (params | self.named_buffers()).items()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = {name: p.value for name, p in self.named_params().items()}
        for name, arr in (params | self.named_buffers()).items():
            arr[:] = state[name]

    def params(self) -> list[Param]:
        return list(self.named_params().values())

    def weight_params(self) -> list[Param]:
        ws: list[Param] = []
        for layer in self.layers:
            ws.extend(layer.weight_params())
        return ws

    def zero_grad(self) -> None:
        for p in self.params():
            p.zero_grad()

    def train(self) -> None:
        for layer in self.layers:
            layer.train()

    def eval(self) -> None:
        for layer in self.layers:
            layer.eval()

    def evaluate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int = 256,
    ) -> tuple[float, float]:
        was_training = [l.training for l in self.layers]
        self.eval()
        loss_sum, correct, n = 0.0, 0, x.shape[0]
        for s in range(0, n, batch_size):
            xb, yb = x[s : s + batch_size], y[s : s + batch_size]
            logits = self.forward(xb)
            loss, _ = softmax_with_cross_entropy(logits, yb)
            loss_sum += loss * xb.shape[0]
            correct += int(np.sum(np.argmax(logits, axis=1) == yb))
        for l, m in zip(self.layers, was_training, strict=True):
            l.training = m
        return loss_sum / n, correct / n
