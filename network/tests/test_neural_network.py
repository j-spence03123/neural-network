import numpy as np
from network.activations import Sigmoid
from network.layers import Dense
from network.losses import MSE
from network.neural_network import Network
from network.old.neuron_np import forward, train_network_batch

X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
T = np.array([[0.0], [1.0], [1.0], [0.0]])
rng = np.random.default_rng(0)
net = Network([Dense(2, 3, Sigmoid(), rng), Dense(3, 1, Sigmoid(), rng)])

# forward matches the old version
old = [(l.weights.copy(), l.biases.copy()) for l in net.layers]
out = net.forward(X)
assert np.allclose(out, forward(X, old))

# one training step matches the old version
net.backward(MSE().backward(out, T))
net.update(1)
for l, (w, b) in zip(net.layers, train_network_batch(X, T, old, 1, 1), strict=True):
   assert np.allclose(l.weights, w) and np.allclose(l.biases, b)