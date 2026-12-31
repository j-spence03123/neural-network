import numpy as np
import math
from network.old.neuron_np import sigmoid, layer, forward_all, forward, output_blame, layer_gradients, pass_blame_back, backprop, update_network, blank_network, add_networks, train_network, layer_gradients_batch, pass_blame_back, pass_blame_back_batch, backprop_batch, train_network_batch, make_batches, shuffle_data, train_mini_batches, init_network
from network.old.neuron import sigmoid as list_sigmoid
from network.old.neuron import layer as list_layer
from network.old.neuron import forward_all as list_forward_all
from network.old.neuron import backprop as list_backprop
from network.old.neuron import update_network as list_update_network
from network.old.neuron import train_network as list_train_network

#numpy sigmoid tests

# 1. the basics
assert math.isclose(sigmoid(np.array([0.0]))[0], 0.5)

# 2. matches the old sigmoid on a spread of values, keeping the order and length
zs = np.array([-50, -10, -2, -1, -0.5, 0, 0.5, 1, 2, 10, 50])
out = sigmoid(zs)
assert out.shape == zs.shape
expected = np.array([list_sigmoid(z) for z in zs])
assert np.allclose(out, expected)
 
# 3. extreme values: right answers and no overflow along the way
with np.errstate(over="raise", invalid="raise", divide="raise"):
    out = sigmoid(np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0]))
assert np.allclose(out, [0.0, 0.268941, 0.5, 0.731059, 1.0], atol=1e-6)
assert not np.any(np.isnan(out))

# 4. every output is between 0 and 1
out = sigmoid(np.linspace(-20, 20, 101))
assert np.all(out >= 0) and np.all(out <= 1)

# 5. symmetry: sigmoid(-z) == 1 - sigmoid(z)
zs = np.array([-3.0, -0.7, 0.0, 0.7, 3.0])
assert np.allclose(sigmoid(-zs), 1 - sigmoid(zs))

# 6. doesn't change the array you pass in
zs = np.array([-1.0, 0.0, 1.0])
sigmoid(zs)
assert np.array_equal(zs, [-1.0, 0.0, 1.0])

# 7. works on a 2-D array 
grid = np.array([[0.0, 1.0, -1.0], [2.0, -2.0, 0.0]])
out = sigmoid(grid)
assert out.shape == (2, 3)
assert np.allclose(out[1], [list_sigmoid(2), list_sigmoid(-2), 0.5])

# numpy layer tests
x = np.array([1.0, 2.0])
W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
b = np.array([0.0, 0.0, -3.0])

# 1. one output per neuron
out = layer(x, W, b)
assert out.shape == (3,)
assert np.allclose(out, [0.731059, 0.880797, 0.5])

# 2. matches the old layer
assert np.allclose(out, list_layer([1, 2], [[1, 0], [0, 1], [1, 1]], [0, 0, -3]))

# 3. 3 neurons but only 1 bias
try:
    layer(x, W, np.array([5.0]))
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

# numpy forward tests
smallList = [([[0.5, -0.3], [0.2, 0.8]], [0.1, -0.1]), ([[1.0, -1.0]], [0.2])]
smallNp = [(np.array(w), np.array(b)) for w, b in smallList]

# 1. every stage, inputs first
stages = forward_all(np.array([1.0, 0.0]), smallNp)
assert len(stages) == 3
assert np.allclose(stages[0], [1, 0])
assert np.allclose(stages[1], [0.645656, 0.524979])
assert np.allclose(stages[2], [0.579489])

# 2. matches the old version
for new, old in zip(stages, list_forward_all([1, 0], smallList), strict=True):
    assert np.allclose(new, old)

# 3. forward returns only the final output
assert np.allclose(forward(np.array([1.0, 0.0]), smallNp), [0.579489])

# 4. no layers: the inputs come straight back
assert np.allclose(forward(np.array([1.0, 2.0]), []), [1, 2])

# numpy backprop helper tests
blame = np.array([0.1, -0.2])

# output_blame
out = output_blame(np.array([0.8, 0.3]), np.array([1.0, 0.0]))
assert np.allclose(out, [-0.064, 0.126])
assert out.shape == (2,)

#layer_gradients: row j = neuron j, column i = input i
wg, bg = layer_gradients(np.array([1.0, 2.0, 3.0]), blame)
assert wg.shape == (2, 3)
assert np.allclose(wg, [[0.1, 0.2, 0.3], [-0.2, -0.4, -0.6]])
assert np.allclose(bg, [0.1, -0.2])

# pass_blame_back
W = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
back = pass_blame_back(blame, W, np.array([0.5, 0.6, 0.7]))
assert back.shape == (3,)
assert np.allclose(back, [-0.175, -0.192, -0.189])

# numpy backprop tests
def to_np(network):
    return [(np.array(w, dtype=float), np.array(b, dtype=float)) for w, b in network]

deepList = [
    ([[1, -1], [0.5, 0.5], [-1, 2]], [0, 0.5, -1]),
    ([[1, 1, 1], [-1, 0, 1]], [0, 0.2]),
    ([[2, -3]], [0.1]),
]

cases = [
    ([1.0, 0.0], [1.0], smallList),
    ([1.0, 2.0], [1.0], deepList),
]
for x, t, net in cases:
    npNet = to_np(net)
    grads = backprop(np.array(x), np.array(t), npNet)
    oldGrads = list_backprop(x, t, net)
    assert len(grads) == len(net)
    for (wg, bg), (oldW, oldB), (w, b) in zip(grads, oldGrads, npNet, strict=True):
        assert wg.shape == w.shape and bg.shape == b.shape
        assert np.allclose(wg, oldW)
        assert np.allclose(bg, oldB)

# numpy update_network tests
npNet = to_np(deepList)
grads = backprop(np.array([1.0, 2.0]), np.array([1.0]), npNet)
newNet = update_network(npNet, grads, 0.5)
oldNew = list_update_network(deepList, list_backprop([1.0, 2.0], [1.0], deepList), 0.5)

# 1. matches the old version
assert len(newNet) == len(deepList)
for (w, b), (oldW, oldB) in zip(newNet, oldNew, strict=True):
    assert np.allclose(w, oldW)
    assert np.allclose(b, oldB)
    assert w.shape == np.array(oldW).shape
    assert b.shape == np.array(oldB).shape

# 2. the original network isn't changed
for (w, b), (origW, origB) in zip(npNet, deepList, strict=True):
    assert np.array_equal(w, origW)
    assert np.array_equal(b, origB)

# numpy blank_network and add_networks tests
npDeep = to_np(deepList)
blank = blank_network(npDeep)
doubled = add_networks(npDeep, npDeep)
same = add_networks(npDeep, blank)
assert len(blank) == len(doubled) == len(same) == 3
for (w, b), (zw, zb), (dw, db), (sw, sb) in zip(npDeep, blank, doubled, same, strict=True):
    assert zw.shape == dw.shape == w.shape
    assert zb.shape == db.shape == b.shape
    assert not zw.any() and not zb.any()
    assert np.array_equal(dw, w * 2) and np.array_equal(db, b * 2)
    assert np.array_equal(sw, w) and np.array_equal(sb, b)

# numpy train_network tests
xorStart = [([[0.5, -0.4], [-0.3, 0.6]], [0.1, -0.2]), ([[0.7, -0.5]], [0.05])]
xorX = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
xorT = np.array([[0.0], [1.0], [1.0], [0.0]])
npStart = to_np(xorStart)

# 1. matches the old version after 10 epochs, shapes included
trained = train_network(xorX, xorT, npStart, 1, 10)
oldTrained = list_train_network(xorX.tolist(), xorT.tolist(), xorStart, 1, 10)
for (w, b), (oldW, oldB) in zip(trained, oldTrained, strict=True):
    assert w.shape == np.array(oldW).shape and b.shape == np.array(oldB).shape
    assert np.allclose(w, oldW)
    assert np.allclose(b, oldB)

# 2. the starting network isn't changed
for (w, b), (origW, origB) in zip(npStart, xorStart, strict=True):
    assert np.array_equal(w, origW) and np.array_equal(b, origB)

# 3. learns XOR
trained = train_network(xorX, xorT, npStart, 1, 5000)
preds = [forward(x, trained)[0] for x in xorX]
assert np.allclose(preds, [0.035311, 0.968992, 0.969990, 0.031651], atol=1e-4)

# numpy layer with a batch: one row per sample
X = np.array([[1.0, 2.0], [0.0, 0.0], [-1.0, 3.0], [0.5, -2.0]])
W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
b = np.array([0.0, 0.0, -3.0])
out = layer(X, W, b)
assert out.shape == (4, 3)
for row, x in zip(out, X, strict=True):
    assert np.allclose(row, list_layer(x.tolist(), W.tolist(), b.tolist()))

# batch layer_gradients: 4 samples, 3 inputs, 2 neurons
inputsB = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.5], [2.0, -1.0, 1.0], [0.5, 0.5, 0.5]])
blameB = np.array([[0.1, -0.2], [0.3, 0.0], [-0.1, 0.4], [0.2, 0.1]])
wg, bg = layer_gradients_batch(inputsB, blameB)
singles = [layer_gradients(i, bl) for i, bl in zip(inputsB, blameB, strict=True)]
assert wg.shape == (2, 3) and bg.shape == (2,)
assert np.allclose(wg, sum(s[0] for s in singles))
assert np.allclose(bg, sum(s[1] for s in singles))

# batch pass_blame_back: 4 samples, 2 neurons, 3 inputs
WB = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
actsB = np.array([[0.5, 0.6, 0.7], [0.1, 0.2, 0.3], [0.9, 0.8, 0.5], [0.4, 0.5, 0.6]])
back = pass_blame_back_batch(blameB, WB, actsB)
assert back.shape == (4, 3)
for row, bl, a in zip(back, blameB, actsB, strict=True):
    assert np.allclose(row, pass_blame_back(bl, WB, a))

# blame for 3 neurons, but the weights only have 2
try:
    pass_blame_back_batch(np.ones((4, 3)), WB, actsB)
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

# backprop_batch: same as adding up the single-sample gradients
npDeep = to_np(deepList)
XB = np.array([[1.0, 2.0], [0.0, 1.0], [-1.0, 0.5], [2.0, -1.0]])
TB = np.array([[1.0], [0.0], [1.0], [0.0]])
total = blank_network(npDeep)
for x, t in zip(XB, TB, strict=True):
    total = add_networks(total, backprop(x, t, npDeep))
for (wg, bg), (tw, tb) in zip(backprop_batch(XB, TB, npDeep), total, strict=True):
    assert wg.shape == tw.shape and bg.shape == tb.shape
    assert np.allclose(wg, tw) and np.allclose(bg, tb)

# train_network_batch: same as train_network
one = train_network(xorX, xorT, npStart, 1, 100)
batch = train_network_batch(xorX, xorT, npStart, 1, 100)
for (w, b), (bw, bb) in zip(one, batch, strict=True):
    assert np.allclose(w, bw) and np.allclose(b, bb)

# targets with the wrong shape: (4,) instead of (4, 1)
try:
    output_blame(np.full((4, 1), 0.5), np.array([0.0, 1.0, 1.0, 0.0]))
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

# make_batches: 5 samples in batches of 2 gives sizes 2, 2, 1

X5 = np.arange(10.0).reshape(5, 2)
T5 = np.arange(5.0).reshape(5, 1)
batches = list(make_batches(X5, T5, 2))
assert [len(x) for x, t in batches] == [2, 2, 1]
assert np.array_equal(np.concatenate([x for x, t in batches]), X5)
assert np.array_equal(np.concatenate([t for x, t in batches]), T5)

# shuffle_data: row i of X5 starts with 2*i, and its target is i
sx, st = shuffle_data(X5, T5, np.random.default_rng(0))
assert sx.shape == X5.shape and st.shape == T5.shape
assert np.array_equal(sx[:, 0], st[:, 0] * 2)            # pairs stay together
assert np.array_equal(np.sort(st[:, 0]), T5[:, 0])       # nothing lost or repeated
assert not np.array_equal(st, T5)                        # the order changed
assert np.array_equal(X5, np.arange(10.0).reshape(5, 2)) # original unchanged

# train_mini_batches
def same_network(net1, net2):
    return all(np.allclose(w1, w2) and np.allclose(b1, b2)
               for (w1, b1), (w2, b2) in zip(net1, net2, strict=True))

# 1. one batch holding everything = the full-batch version
mini = train_mini_batches(xorX, xorT, npStart, 1, 100, 4, np.random.default_rng(0))
assert same_network(mini, train_network_batch(xorX, xorT, npStart, 1, 100))

# 2. one epoch with batches of 3: sizes 3 then 1, so two updates
mini = train_mini_batches(xorX, xorT, npStart, 1, 1, 3, np.random.default_rng(0))
sx, st = shuffle_data(xorX, xorT, np.random.default_rng(0))
step1 = train_network_batch(sx[:3], st[:3], npStart, 1, 1)
step2 = train_network_batch(sx[3:], st[3:], step1, 1, 1)
assert same_network(mini, step2)

# 3. learns XOR in batches of 2
mini = train_mini_batches(xorX, xorT, npStart, 1, 5000, 2, np.random.default_rng(0))
assert np.allclose(forward(xorX, mini)[:, 0], [0.019, 0.983, 0.984, 0.017], atol=0.002)

# 4. the starting network isn't changed
assert same_network(npStart, to_np(xorStart))

# init_network
net = init_network([784, 30, 10], np.random.default_rng(0))
assert [w.shape for w, b in net] == [(30, 784), (10, 30)]
assert [b.shape for w, b in net] == [(30,), (10,)]
assert abs(net[0][0].std() * np.sqrt(784) - 1) < 0.05    # spread is 1/sqrt(inputs)
assert abs(net[0][0].mean()) < 0.002                     # centred on 0
assert all(not b.any() for w, b in net)                  # biases are zero
assert forward(np.ones((5, 784)), net).shape == (5, 10)  # works on a batch

# any number of layers
net = init_network([2, 3, 2, 1], np.random.default_rng(0))
assert [w.shape for w, b in net] == [(3, 2), (2, 3), (1, 2)]
assert [b.shape for w, b in net] == [(3,), (2,), (1,)]