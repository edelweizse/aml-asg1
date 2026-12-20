import numpy as np
from .base import Layer

class Dropout(Layer):
    def __init__(
            self,
            p: float = 0.5,
            rng: np.random.Generator | None = None
    ) -> None:
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"p must be in [0, 1), got {p}")
        self.p = float(p)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.fixed_mask: np.ndarray | None = None
        self.last_mask: np.ndarray | None = None
        self._scaled_mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self.last_mask = None
            self._scaled_mask = None
            return x

        keep_prob = 1.0 - self.p
        if self.fixed_mask is not None:
            mask = self.fixed_mask.astype(x.dtype, copy=False)
        else:
            mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype)

        self.last_mask = mask
        self._scaled_mask = mask / keep_prob
        return x * self._scaled_mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return dout
        assert self._scaled_mask is not None
        return dout * self._scaled_mask