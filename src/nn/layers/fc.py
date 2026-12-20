import numpy as np
import numpy.typing as npt

from ..param import Param
from .base import Layer

class FullyConnected(Layer):
    """Affine layer with He/Kaiming init."""

    def __init__(
            self,
            in_features: int,
            out_features: int,
            rng: np.random.Generator | None = None,
            dtype: npt.DTypeLike = np.float64    
    ) -> None:
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / in_features)
        self.W = Param(rng.normal(0.0, scale, size=(in_features, out_features)).astype(dtype))
        self.b = Param(np.zeros((out_features,), dtype=dtype))
        self._x_cache: np.ndarray | None = None

    def forward(self, x:np.ndarray) -> np.ndarray:
        self._x_cache = x
        return x @ self.W.value + self.b.value

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_cache is not None
        self.W.grad += self._x_cache.T @ dout
        self.b.grad += np.sum(dout, axis=0)
        return dout @ self.W.value.T

    def params(self) -> dict[str, Param]:
        return {'W': self.W, 'b': self.b}

    def weight_params(self) -> dict[str, Param]:
        return {'W': self.W}