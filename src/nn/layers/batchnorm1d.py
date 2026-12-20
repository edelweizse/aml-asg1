import numpy as np
import numpy.typing as npt

from ..param import Param
from .base import Layer

class BatchNorm1d(Layer):
    def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            momentum: float = 0.9,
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
        if self.training:
            n = x.shape[0]
            mu = np.mean(x, axis=0)
            xc = x - mu
            var = np.mean(xc ** 2, axis=0) # biased var
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = xc * inv_std

            unbiased_var = var * (n / max(n-1, 1)) if n > 1 else var
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var

            self._cache = (x_hat, inv_std, n)
            return self.gamma.value * x_hat + self.beta.value
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) * inv_std
            self._cache = (x_hat, inv_std, x.shape[0])
            return self.gamma.value * x_hat + self.beta.value

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std, n = self._cache

        self.gamma.grad += np.sum(dout * x_hat, axis=0)
        self.beta.grad += np.sum(dout, axis=0)
        dx_hat = dout * self.gamma.value

        if self.training:
            return (inv_std / n) * (
                n * dx_hat
                - np.sum(dx_hat, axis=0)
                - x_hat * np.sum(dx_hat * x_hat, axis=0)
            )
        else:
            return dx_hat * inv_std

    def params(self) -> dict[str, Param]:
        return {'gamma': self.gamma, 'beta': self.beta}