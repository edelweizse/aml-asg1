import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .base import Layer

class MaxPool2d(Layer):
    """Vectorised 2D Max Pooling layer (fast non-overlapping path + overlapping sliding-window path)."""
    def __init__(
            self,
            kernel_size: int | tuple[int, int],
            stride: int | tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            self.kH, self.kW = kernel_size, kernel_size
        else:
            self.kH, self.kW = kernel_size

        if stride is None:
            self.sH, self.sW = self.kH, self.kW
        elif isinstance(stride, int):
            self.sH, self.sW = stride, stride
        else:
            self.sH, self.sW = stride

        self._cache: tuple[tuple[int, int, int, int], np.ndarray, int, int, bool] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        h_out = (h - self.kH) // self.sH + 1
        w_out = (w - self.kW) // self.sW + 1

        fast_non_overlap = (
            self.sH == self.kH
            and self.sW == self.kW
            and h_out * self.kH == h
            and w_out * self.kW == w
        )

        if fast_non_overlap:
            reshaped = x.reshape(n, c, h_out, self.kH, w_out, self.kW).transpose(0,1,2,4,3,5)
            flat = reshaped.reshape(n, c, h_out, w_out, self.kH * self.kW)
        else:
            windows = sliding_window_view(x, (self.kH, self.kW), axis=(2,3))[:,:,::self.sH,::self.sW,:,:]
            flat = windows.reshape(n, c, h_out, w_out, self.kH * self.kW)
        
        argmax = np.argmax(flat, axis=-1)
        out = np.take_along_axis(flat, argmax[..., None], axis=-1)[..., 0]
        self._cache = ((n, c, h, w), argmax, h_out, w_out, fast_non_overlap)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_shape, argmax, h_out, w_out, fast_non_overlap = self._cache
        n, c, h, w = x_shape

        dflat = np.zeros((n, c, h_out, w_out, self.kH * self.kW), dtype=dout.dtype)
        np.put_along_axis(dflat, argmax[..., None], dout[..., None], axis=-1)
        dwindows = dflat.reshape(n, c, h_out, w_out, self.kH, self.kW)

        if fast_non_overlap:
            return dwindows.transpose(0,1,2,4,3,5).reshape(n,c,h,w)
        
        dx = np.zeros(x_shape, dtype=dout.dtype)
        for kh in range(self.kH):
            h_end = kh + self.sH * h_out
            for kw in range(self.kW):
                w_end = kw + self.sW * w_out
                dx[:,:,kh:h_end:self.sH,kw:w_end:self.sW] += dwindows[:,:,:,:,kh,kw]
        return dx

    
