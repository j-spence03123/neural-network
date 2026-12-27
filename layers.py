import numpy as np
from abc import ABC, abstractmethod

class Layer(ABC):

    @abstractmethod
    def forward(self, inputs):
        pass

    @abstractmethod
    def backward(self, grad):
        pass

class Dense(Layer):
    def __init__(self, inputs, neurons, activation, rng):
        self.activation = activation
        big_weights = rng.normal(size=(neurons, inputs))
        self.weights = big_weights / np.sqrt(inputs)
        self.biases = np.zeros(neurons)
            
    def forward(self, inputs):
        self.inputs = inputs
        if(len(self.weights) != len(self.biases)):
            errTxt = f"Number of weights and biases don't match, {len(self.weights)} weights, {len(self.biases)} biases"
            raise ValueError(errTxt)
        self.z = (inputs @ self.weights.T) + self.biases
        self.a = self.activation.forward(self.z)
        return self.a

    def backward(self, grad):
        blame = self.activation.backward(self.z, self.a, grad)
        self.weight_grads = blame.T @ self.inputs
        self.bias_grads = np.sum(blame, axis=0)
        total = blame @ self.weights
        return total

    def update(self, learning_rate):
        self.weights = (self.weights - (learning_rate * self.weight_grads))
        self.biases = (self.biases - (learning_rate * self.bias_grads))
