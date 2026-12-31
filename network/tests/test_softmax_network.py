import numpy as np
from network.activations import Sigmoid, Softmax
from network.layers import Dense
from network.losses import Cross_Entropy
from network.neural_network import Network
from network.train import train

# 3 classes: both inputs low, only the second high, only the first high
X = np.array([[0.0, 0.0], [0.1, 0.2], [0.0, 1.0], [0.2, 0.9], [1.0, 0.0], [0.9, 0.1]])
T = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
              [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
              [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

def fresh_network():
    rng = np.random.default_rng(0)
    return Network([Dense(2, 4, Sigmoid(), rng), Dense(4, 3, Softmax(), rng)])

loss = Cross_Entropy()

# gradient check: nudge each weight and bias, and measure how the loss really changes
net = fresh_network()
net.backward(loss.backward(net.forward(X), T))
nudge = 1e-5
for layer in net.layers:
    for values, grads in ((layer.weights, layer.weight_grads), (layer.biases, layer.bias_grads)):
        for i in np.ndindex(values.shape):
            original = values[i]
            values[i] = original + nudge
            loss_up = loss.forward(net.forward(X), T)
            values[i] = original - nudge
            loss_down = loss.forward(net.forward(X), T)
            values[i] = original
            assert np.isclose(grads[i], (loss_up - loss_down) / (2 * nudge), atol=1e-6)

# it learns to pick the right class for every sample
net = fresh_network()
losses = train(X, T, net, 1, 1000, 2, np.random.default_rng(1), loss)
assert losses[-1] < 0.05 < losses[0]
assert np.array_equal(net.forward(X).argmax(axis=1), T.argmax(axis=1))