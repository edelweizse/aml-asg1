import numpy as np

from .base import Layer


class Flatten(Layer):
    """Flatten spatial/channel dimensions (N, ...) -> (N, -1)."""

    def __init__(self) -> None:
        super().__init__()
        self._in_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._in_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._in_shape is not None
        return dout.reshape(self._in_shape)
