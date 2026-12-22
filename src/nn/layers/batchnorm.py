import numpy as np
import numpy.typing as npt

from ..param import Param
from .base import Layer


class _BatchNorm(Layer):
    """Shared BatchNorm: normalises over `axes`, one gamma/beta per feature (axis 1)."""

    axes: tuple[int, ...]

    def __init__(
        self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, dtype: npt.DTypeLike = np.float64
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.momentum = float(momentum)

        self.gamma = Param(np.ones((num_features,), dtype=dtype))
        self.beta = Param(np.zeros((num_features,), dtype=dtype))
        self.running_mean = np.zeros((num_features,), dtype=dtype)
        self.running_var = np.ones((num_features,), dtype=dtype)
        self._cache: tuple[np.ndarray, np.ndarray, int] | None = None

    def _expand(self, v: np.ndarray) -> np.ndarray:
        """(F,) -> (1, F) or (1, F, 1, 1), broadcastable against the input"""
        return v.reshape(1, -1, *([1] * (len(self.axes) - 1)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        n = x.size // x.shape[1]
        if self.training:
            mu = np.mean(x, axis=self.axes)
            xc = x - self._expand(mu)
            var = np.mean(xc**2, axis=self.axes)  # biased var

            unbiased_var = var * (n / max(n - 1, 1))
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var
        else:
            xc = x - self._expand(self.running_mean)
            var = self.running_var

        inv_std = self._expand(1.0 / np.sqrt(var + self.eps))
        x_hat = xc * inv_std
        self._cache = (x_hat, inv_std, n)
        return self._expand(self.gamma.value) * x_hat + self._expand(self.beta.value)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std, n = self._cache

        self.gamma.grad += np.sum(dout * x_hat, axis=self.axes)
        self.beta.grad += np.sum(dout, axis=self.axes)
        dx_hat = dout * self._expand(self.gamma.value)
        if not self.training:
            return dx_hat * inv_std

        sum_dx_hat = np.sum(dx_hat, axis=self.axes, keepdims=True)
        sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=self.axes, keepdims=True)
        return (inv_std / n) * (n * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)

    def params(self) -> dict[str, Param]:
        return {"gamma": self.gamma, "beta": self.beta}

    def buffers(self) -> dict[str, np.ndarray]:
        return {"running_mean": self.running_mean, "running_var": self.running_var}


class BatchNorm1d(_BatchNorm):
    """Batch Normalisation over (N, F) features."""

    axes = (0,)


class BatchNorm2d(_BatchNorm):
    """Batch Normalisation over (N, C, H, W) feature maps."""

    axes = (0, 2, 3)
