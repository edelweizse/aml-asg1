import numpy as np
import numpy.typing as npt

from ..param import Param
from .base import Layer

class BatchNorm2d(Layer):
    """2D Batch Normalisation over (N, C, H, W) feature maps."""
    def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            momentum: float = 0.1,
            dtype: npt.DTypeLike = np.float64
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)

        self.gamma = Param(np.ones((num_features,), dtype=dtype))
        self.beta = Param(np.zeros((num_features,), dtype=dtype))
        self.running_mean = np.zeros((num_features,), dtype=dtype)
        self.running_var = np.ones((num_features,), dtype=dtype)
        self._cache: tuple[np.ndarray, np.ndarray, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        gamma = self.gamma.value[None, :, None, None]
        beta = self.beta.value[None, :, None, None]
        if self.training:
            m = x.shape[0] * x.shape[2] * x.shape[3]
            mu = np.mean(x, axis=(0, 2, 3))
            xc = x - mu[None, :, None, None]
            var = np.mean(xc ** 2, axis=(0,2,3))
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = xc * inv_std[None, :, None, None]

            unbiased_var = var * (m / max(m-1, 1)) if m > 1 else var
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var
            self._cache = (x_hat, inv_std, m)
            return gamma * x_hat + beta
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x -self.running_mean[None, :, None, None]) * inv_std[None, :, None, None]
            self._cache = (x_hat, inv_std, x.shape[0] * x.shape[2] * x.shape[3])
            return gamma * x_hat + beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std, m = self._cache

        self.gamma.grad += np.sum(dout * x_hat, axis=(0,2,3))
        self.beta.grad += np.sum(dout, axis=(0,2,3))

        dx_hat = dout * self.gamma.value[None, :, None, None]
        if self.training:
            sum_dx_hat = np.sum(dx_hat, axis=(0,2,3), keepdims=True)
            sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=(0,2,3), keepdims=True)
            return (inv_std[None, :, None, None] / m) * (m * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)
        else:
            return dx_hat * inv_std[None, :, None, None]

    def params(self) -> dict[str, Param]:
        return {'gamma': self.gamma, 'beta': self.beta}