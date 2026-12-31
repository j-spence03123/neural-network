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
        neg_exp = np.exp(z[neg])
        result[neg] = neg_exp / (neg_exp + 1)
        result[z >= 0] = 1/(1 + np.exp(-z[z >= 0]))
        return result

    def backward(self, z, a, grad):
        return grad * a * (1 - a)

class Softmax(Activation):

    def forward(self, z):
        safe_z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(safe_z) 
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    #currently using simple diff calc, must be used with cross entropy
    def backward(self, z, a, grad):
        return grad

