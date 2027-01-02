import numpy as np
from network.activations import Sigmoid
from network.layers import Dense
from network.losses import MSE
from network.neural_network import Network
from network.train import train, make_batches
from network.old.neuron_np import train_network_batch
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
T = np.array([[10.0], [30.0], [50.0], [70.0]])   # target = first input * 10

# sizes: 4 samples, batch size 3 -> batches of 3 and 1
batches = make_batches(X, T, 3, np.random.default_rng(0))
assert len(batches) == 2
assert batches[0][0].shape == (3, 2) and batches[0][1].shape == (3, 1)
assert batches[1][0].shape == (1, 2) and batches[1][1].shape == (1, 1)

# every input is still paired with its own target
for inputs, targets in batches:
    assert np.array_equal(inputs[:, :1] * 10, targets)

# every sample appears exactly once
seen = np.concatenate([inputs for inputs, _ in batches])
assert sorted(seen[:, 0].tolist()) == [1.0, 3.0, 5.0, 7.0]

# different epochs group the samples differently
rng = np.random.default_rng(0)
first_batches = {tuple(sorted(make_batches(X, T, 2, rng)[0][0][:, 0].tolist())) for _ in range(50)}
assert len(first_batches) == 6

# the originals aren't changed
assert np.array_equal(X[:, 0], [1.0, 3.0, 5.0, 7.0])

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_T = np.array([[0.0], [1.0], [1.0], [0.0]])

def fresh_network():
    rng = np.random.default_rng(0)
    return Network([Dense(2, 3, Sigmoid(), rng), Dense(3, 1, Sigmoid(), rng)])

# full batch matches the old version, for 1 epoch and for 100
for epochs in (1, 100):
    net = fresh_network()
    old = [(l.weights.copy(), l.biases.copy()) for l in net.layers]
    losses = train(XOR_X, XOR_T, net, 1, epochs, 4, np.random.default_rng(1), MSE())
    expected = train_network_batch(XOR_X, XOR_T, old, 1, epochs)
    for l, (w, b) in zip(net.layers, expected, strict=True):
        assert np.allclose(l.weights, w)
        assert np.allclose(l.biases, b)
    assert len(losses) == epochs

# mini-batches: every epoch must use all 4 samples
net = fresh_network()
losses = train(XOR_X, XOR_T, net, 1, 3, 3, np.random.default_rng(1), MSE())
assert np.allclose(losses, [0.25025376, 0.25665603, 0.26679016])

# it learns XOR
net = fresh_network()
losses = train(XOR_X, XOR_T, net, 1, 5000, 4, np.random.default_rng(1), MSE())
assert np.isclose(losses[0], 0.25908219)
assert np.isclose(losses[-1], 0.00077041)
assert np.array_equal(net.forward(XOR_X).round(), XOR_T)