import numpy as np
from abc import ABC, abstractmethod

class Losses(ABC):
    @abstractmethod
    def forward(self, outputs, targets):
        pass

    @abstractmethod
    def backward(self, outputs, targets):
        pass

class MSE(Losses):
    def forward(self, outputs, targets):
        if(outputs.shape != targets.shape):
            errTxt = f"Output and target lengths don't match, {len(outputs)} outputs, {len(targets)} targets"
            raise ValueError(errTxt)
        error = outputs - targets
        squared_error = error ** 2 / len(targets)
        squared_sum = np.sum(squared_error) 
        return squared_sum
    
    def backward(self, outputs, targets):
        if(outputs.shape != targets.shape):
            errTxt = f"Output and target lengths don't match, {len(outputs)} outputs, {len(targets)} targets"
            raise ValueError(errTxt)
        return 2 * ((outputs-targets)/len(targets))