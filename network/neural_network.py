import numpy as np

class Network():
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        curr_input = inputs
        for layer in self.layers:
            curr_input = layer.forward(curr_input)
        return curr_input
            
    def backward(self, grad):
        curr_grad = grad
        for layer in reversed(self.layers):
            curr_grad = layer.backward(curr_grad)
        return curr_grad

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)
