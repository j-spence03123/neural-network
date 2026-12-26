import numpy as np
from abc import ABC, abstractmethod

class Losses(ABC):
    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def backward(self):
        pass
    