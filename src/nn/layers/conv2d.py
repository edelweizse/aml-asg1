import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from ..param import Param
from .base import Layer


class Conv2d(Layer):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        rng: np.random.Generator | None = None,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kH, self.kW = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.padding = padding

        rng = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / (in_channels * self.kH * self.kW))
        self.W = Param(rng.normal(0.0, scale, size=(out_channels, in_channels, self.kH, self.kW)).astype(dtype))
        self.b = Param(np.zeros((out_channels,), dtype=dtype))
        self._cache: tuple[tuple[int, int, int, int], np.ndarray, int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c_in, h, w = x.shape
        pad, s = self.padding, self.stride
        h_out = (h + 2 * pad - self.kH) // s + 1
        w_out = (w + 2 * pad - self.kW) // s + 1

        x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad > 0 else x
        windows = sliding_window_view(x_pad, (self.kH, self.kW), axis=(2, 3))[:, :, ::s, ::s, :, :]
        cols = np.ascontiguousarray(windows.transpose(0, 2, 3, 1, 4, 5)).reshape(
            n * h_out * w_out, c_in * self.kH * self.kW
        )

        w_flat = self.W.value.reshape(self.out_channels, -1)
        out = (cols @ w_flat.T + self.b.value).reshape(n, h_out, w_out, self.out_channels).transpose(0, 3, 1, 2)
        self._cache = ((n, c_in, h, w), cols, h_out, w_out)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        (n, c_in, h, w), cols, h_out, w_out = self._cache
        pad, s = self.padding, self.stride

        dout_2d = np.ascontiguousarray(dout.transpose(0, 2, 3, 1)).reshape(n * h_out * w_out, self.out_channels)
        self.W.grad += (dout_2d.T @ cols).reshape(self.W.value.shape)
        self.b.grad += np.sum(dout_2d, axis=0)

        w_flat = self.W.value.reshape(self.out_channels, -1)
        dcols = (dout_2d @ w_flat).reshape(n, h_out, w_out, c_in, self.kH, self.kW).transpose(0, 3, 1, 2, 4, 5)

        dx_pad = np.zeros((n, c_in, h + 2 * pad, w + 2 * pad), dtype=dout.dtype)
        for kh in range(self.kH):
            for kw in range(self.kW):
                dx_pad[:, :, kh : kh + s * h_out : s, kw : kw + w_out * s : s] += dcols[:, :, :, :, kh, kw]
        return dx_pad[:, :, pad:-pad, pad:-pad] if pad > 0 else dx_pad

    def params(self) -> dict[str, Param]:
        return {"W": self.W, "b": self.b}

    def weight_params(self) -> list[Param]:
        return [self.W]
