import numpy as np


class Param:
    """Learnable parameter with gradient tracking."""

    def __init__(self, value: np.ndarray) -> None:
        self.value: np.ndarray = np.asarray(value)
        self.grad: np.ndarray = np.zeros_like(self.value)

    def zero_grad(self) -> None:
        """Reset the gradient to zero."""
        self.grad.fill(0.0)
