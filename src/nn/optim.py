import math
from typing import Iterable
import numpy as np
from .param import Param

class Optimizer:
    def __init__(self, params: Iterable[Param], lr: float) -> None:
        self.params = list(params)
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(
            self,
            params: Iterable[Param],
            lr: float = 1e-2,
            momentum: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.v = [np.zeros_like(p.value) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self.v):
            if self.momentum > 0.0:
                v *= self.momentum
                v += p.grad
                p.value -= self.lr * v
            else:
                p.value -= self.lr * p.grad

class Adam(Optimizer):
    def __init__(
            self,
            params: Iterable[Param],
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.t = 0
        self.m = [np.zeros_like(p.value) for p in self.params]
        self.v = [np.zeros_like(p.value) for p in self.params]

    def step(self) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * p.grad
            v *= self.beta2
            v += (1.0 - self.beta2) * (p.grad ** 2)
            p.value -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)

class CosineAnnealingLR:
    def __init__(
            self,
            optimizer: Optimizer,
            total_epochs: int,
            min_lr: float = 1e-5,
    ) -> None:
        self.optimizer = optimizer
        self.total_epochs = int(total_epochs)
        self.base_lr = float(optimizer.lr)
        self.min_lr = float(min_lr)
        self.epoch = 0

    def step(self) -> float:
        self.epoch += 1
        progress = min(max(self.epoch / max(1, self.total_epochs), 0.0), 1.0)
        lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        self.optimizer.lr = lr
        return lr


        