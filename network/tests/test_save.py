import numpy as np
from network.neural_network import Network
from network.layers import Dense
from network.activations import Sigmoid, Softmax
from network.save import save_weights, load_weights

def make(seed):
    rng = np.random.default_rng(seed)
    return Network([Dense(4, 5, Sigmoid(), rng),
                    Dense(5, 3, Sigmoid(), rng),
                    Dense(3, 2, Softmax(), rng)])

x = np.array([[0.1, 0.2, 0.3, 0.4]])
path = "network/data/test_weights.npz"

a, b = make(0), make(1)
assert not np.allclose(a.forward(x), b.forward(x))
save_weights(a, path)
load_weights(b, path)
assert np.allclose(a.forward(x), b.forward(x))
print("save and load work!")