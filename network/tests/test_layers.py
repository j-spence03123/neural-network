from network.old.neuron_np import init_network
import numpy as np
from network.activations import Sigmoid
from network.old.neuron_np import layer, layer_gradients_batch
from network.layers import Dense

dense = Dense(3, 2, Sigmoid(), np.random.default_rng(0))
w, b = init_network([3, 2], np.random.default_rng(0))[0]
assert np.allclose(dense.weights, w) and np.allclose(dense.biases, b)

# a single input still works
assert Dense(1, 2, Sigmoid(), np.random.default_rng(0)).weights.shape == (2, 1)

X = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.5], [2.0, -1.0, 1.0], [0.5, 0.5, 0.5]])
W = np.array([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]])
b = np.array([0.1, -0.1])
dense = Dense(3, 2, Sigmoid(), np.random.default_rng(0))
dense.weights, dense.biases = W, b

out = dense.forward(X)
assert np.allclose(out, layer(X, W, b))

grad = np.array([[0.1, -0.2], [0.3, 0.0], [-0.1, 0.4], [0.2, 0.1]])
back = dense.backward(grad)
blame = grad * out * (1 - out)
wg, bg = layer_gradients_batch(X, blame)
assert np.allclose(dense.weight_grads, wg) and np.allclose(dense.bias_grads, bg)
assert back.shape == (4, 3) and np.allclose(back, blame @ W)