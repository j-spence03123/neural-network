import numpy as np
from abc import ABC, abstractmethod

class Activation(ABC):

    @abstractmethod
    def forward(self, z):
        pass

    @abstractmethod
    def backward(self, z, a, grad):
        pass

class Sigmoid(Activation):

    def forward(self, z):
        result = np.empty_like(z, dtype=float)
        neg = z < 0
        result[neg] = np.exp(z[neg]) / (np.exp(z[neg]) + 1)
        result[z >= 0] = 1/(1 + np.exp(-z[z >= 0]))
        return result

    def backward(self, z, a, grad):
        return grad * a * (1 - a)