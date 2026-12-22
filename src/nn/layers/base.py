import numpy as np

from ..param import Param


class Layer:
    """Base shared interface for all layers."""

    def __init__(self) -> None:
        self.training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict[str, Param]:
        return {}

    def buffers(self) -> dict[str, np.ndarray]:
        """Non-learnable state (e.g. BatchNorm running stats)"""
        return {}

    def weight_params(self) -> list[Param]:
        """Weights subject to L2"""
        return []

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False
