from network.old.neuron import (weighted_sum, sigmoid, mse, neuron, gradients, sigmoid_derivative, train_step, train, layer, forward, forward_all, output_blame, layer_gradients, pass_blame_back, backprop, update_network, blank_network, add_networks, divide_network_by_inputs, train_network)
import math

#weighted sum tests
assert math.isclose(weighted_sum([2, 3], [0.5, -1], 1), -1)
assert math.isclose(weighted_sum([2, 3], [0.5, -1], 4), 2)
assert math.isclose(weighted_sum([1, 2], [3, 4], 0), 11)
assert math.isclose(weighted_sum([0, 0], [5, 5], 0), 0)

#sigmoid tests
assert math.isclose(sigmoid(0), 0.5)
assert math.isclose(sigmoid(-1), 0.268941, rel_tol=0.00001)
assert math.isclose(sigmoid(1), 0.731059, rel_tol=0.00001)
assert math.isclose(sigmoid(1000), 1.0, rel_tol=0.00001)
assert math.isclose(sigmoid(-1000), 0.0, abs_tol=1e-8)
assert math.isclose(sigmoid(-50), 0.0, abs_tol=1e-8)

#mse tests
assert math.isclose(mse([1], [1]), 0.0)
assert math.isclose(mse([3], [1]), 4)
assert math.isclose(mse([-1], [1]), 4)
assert math.isclose(mse([0, 0], [1, 1]), 1)
assert math.isclose(mse([0.5, 0.5], [0, 1]), 0.25)
assert math.isclose(mse([1, 2, 3], [1, 2, 5]), 1.333333, rel_tol=0.000001)
try:
    mse([1, 2], [1])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass
try:
    mse([], [])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

#neuron tests
assert math.isclose(neuron([2, 3], [0.5, -1], 1), 0.268941, rel_tol=0.00001)

#sigmoid derivative tests
assert math.isclose(sigmoid_derivative(sigmoid(0)), 0.25)
assert math.isclose(sigmoid_derivative(sigmoid(-1)), 0.196612, rel_tol=0.00001)
assert math.isclose(sigmoid_derivative(sigmoid(1)), 0.196612, rel_tol=0.00001 )
assert math.isclose(sigmoid_derivative(sigmoid(1000)), 0.0, abs_tol = 1e-8)
assert math.isclose(sigmoid_derivative(sigmoid(-1000)), 0.0, abs_tol = 1e-8)

#gradient tests
weightGradients, biasGradient = gradients([2], [0.5], 0, 1)
assert len(weightGradients) == 1
assert math.isclose(weightGradients[0], -0.211508, rel_tol=0.00001)
assert math.isclose(biasGradient, -0.105754, rel_tol=0.00001)

weightGradients, biasGradient = gradients([1, -2], [0.3, 0.1], 0.2, 0)
assert len(weightGradients) == 2
assert math.isclose(weightGradients[0], 0.280854, rel_tol=0.00001)
assert math.isclose(weightGradients[1], -0.561709, rel_tol=0.00001)
assert math.isclose(biasGradient, 0.280854, rel_tol=0.00001)

try:
    gradients([1, 2], [0.5], 0, 1)
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

#train step tests
newWeights, newBias = train_step([1, -2], [0.3, 0.1], 0.2, 0, 0.5)
assert math.isclose(newWeights[0], 0.159573, rel_tol=0.00001)
assert math.isclose(newWeights[1], 0.380854, rel_tol=0.00001)
assert math.isclose(newBias, 0.059573, rel_tol=0.00001)

Weights, Bias = train_step([2], [0.5], 0, 1, 0.5)
newWeights = list(Weights)
newBias = Bias
assert math.isclose(newWeights[0], 0.605754, rel_tol=0.00001)
assert math.isclose(newBias, 0.052877, rel_tol=0.00001)
for i in range(0,99):
    newWeights, newBias = train_step([2], newWeights, newBias, 1, 0.5)
    if i == 0:
        assert math.isclose(newWeights[0], 0.681388, rel_tol=0.00001)
        assert math.isclose(newBias, 0.090694, rel_tol=0.00001)
    if i == 8:
        assert math.isclose(newWeights[0], 0.960144, rel_tol=0.00001)
        assert math.isclose(newBias, 0.230072, rel_tol=0.00001)
    if i == 98:
        assert math.isclose(newWeights[0], 1.449913, rel_tol=0.00001)
        assert math.isclose(newBias, 0.474957, rel_tol=0.00001)


weights = [0.5]
nWeights, bias = train_step([2], weights, 0.2, 0, 0.5)
assert weights == [0.5]

#train tests for AND gate
andInputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
andTargets = [0, 0, 0, 1]
w, b = train(andInputs, andTargets, [0, 0], 0, 1, 1)
assert math.isclose(w[0], 0.0, abs_tol=1e-8)
assert math.isclose(w[1], 0.0, abs_tol=1e-8)
assert math.isclose(b, -0.125, rel_tol=0.00001)
predictions = [neuron(x, w, b) for x in andInputs]


w, b = train(andInputs, andTargets, [0, 0], 0, 1, 2)
assert math.isclose(w[0], 0.007772, rel_tol=0.0001)
assert math.isclose(w[1], 0.007772, rel_tol=0.0001)
assert math.isclose(b, -0.233969, rel_tol=0.00001)
predictions = [neuron(x, w, b) for x in andInputs]


w, b = train(andInputs, andTargets, [0, 0], 0, 1, 1000)
assert math.isclose(w[0], 4.644646, rel_tol=0.00001)
assert math.isclose(w[1], 4.644646, rel_tol=0.00001)
assert math.isclose(b, -7.064355, rel_tol=0.00001)
predictions = [neuron(x, w, b) for x in andInputs]

assert math.isclose(mse(predictions, andTargets), 0.005714, rel_tol=0.0001)

startWeights = [0, 0]
train(andInputs, andTargets, startWeights, 0, 1, 5)
assert startWeights == [0, 0]

#tests for layer function

# one neuron in the layer
out = layer([2, 3], [[0.5, -1]], [1])
assert len(out) == 1
assert math.isclose(out[0], 0.268941, rel_tol=0.00001)

# two neurons 
out = layer([0, 1], [[10, 10], [-10, -10]], [-5, 15])
assert len(out) == 2
assert math.isclose(out[0], 0.993307, rel_tol=0.00001)
assert math.isclose(out[1], 0.993307, rel_tol=0.00001)

# three neurons, each with different weights
out = layer([1, 2], [[1, 0], [0, 1], [1, 1]], [0, 0, -3])
assert len(out) == 3
assert math.isclose(out[0], 0.731059, rel_tol=0.00001)
assert math.isclose(out[1], 0.880797, rel_tol=0.00001)
assert math.isclose(out[2], 0.5, rel_tol=0.00001)

# one input, two neurons
out = layer([0.5], [[2], [-2]], [0, 0])
assert math.isclose(out[0], 0.731059, rel_tol=0.00001)
assert math.isclose(out[1], 0.268941, rel_tol=0.00001)

# mismatched weights and biases (2 weight lists, 1 bias)
try:
    layer([0, 1], [[10, 10], [-10, -10]], [-5])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

# a neuron's weights don't match the number of inputs
try:
    layer([0, 1, 1], [[10, 10]], [-5])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

xorInputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
xorTargets = [0, 1, 1, 0]
for i in range(len(xorInputs)):
    hidden = layer(xorInputs[i], [[10, 10], [-10, -10]], [-5, 15])
    output = layer(hidden, [[10, 10]], [-15])
    assert len(output) == 1
    assert abs(output[0] - xorTargets[i]) < 0.01

#testing for forward function

# XOR network: same results as calling layer twice by hand
xorNetwork = [
    ([[10, 10], [-10, -10]], [-5, 15]),
    ([[10, 10]], [-15]),
]
xorInputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
xorTargets = [0, 1, 1, 0]
for i in range(len(xorInputs)):
    out = forward(xorInputs[i], xorNetwork)
    assert len(out) == 1
    assert abs(out[0] - xorTargets[i]) < 0.01

# one layer: should give the same as calling layer() once
out = forward([1, 2], [([[1, 0], [0, 1], [1, 1]], [0, 0, -3])])
assert len(out) == 3
assert math.isclose(out[0], 0.731059, rel_tol=0.00001)
assert math.isclose(out[1], 0.880797, rel_tol=0.00001)
assert math.isclose(out[2], 0.5, rel_tol=0.00001)

# three layers with different sizes: 2 inputs → 3 neurons → 2 neurons → 1 neuron
deepNetwork = [
    ([[1, -1], [0.5, 0.5], [-1, 2]], [0, 0.5, -1]),
    ([[1, 1, 1], [-1, 0, 1]], [0, 0.2]),
    ([[2, -3]], [0.1]),
]
out = forward([1, 2], deepNetwork)
assert len(out) == 1
assert math.isclose(out[0], 0.447795, rel_tol=0.00001)

# no layers: the inputs come straight back
assert forward([0.5, -0.5], []) == [0.5, -0.5]


# XOR network
stages = forward_all([0, 1], xorNetwork)
assert len(stages) == 3
assert stages[0] == [0, 1]
assert math.isclose(stages[1][0], 0.993307, rel_tol=0.00001)
assert math.isclose(stages[1][1], 0.993307, rel_tol=0.00001)
assert math.isclose(stages[2][0], 0.992356, rel_tol=0.00001)

stages = forward_all([0, 0], xorNetwork)
assert math.isclose(stages[1][0], 0.006693, rel_tol=0.0001)
assert math.isclose(stages[1][1], 0.999999, rel_tol=0.00001)
assert math.isclose(stages[2][0], 0.007153, rel_tol=0.0001)

# three-layer network: the per-layer values from the forward tests
stages = forward_all([1, 2], deepNetwork)
assert len(stages) == 4
assert stages[0] == [1, 2]
assert [len(s) for s in stages] == [2, 3, 2, 1]
assert math.isclose(stages[1][0], 0.268941, rel_tol=0.00001)
assert math.isclose(stages[1][2], 0.880797, rel_tol=0.00001)
assert math.isclose(stages[2][0], 0.883966, rel_tol=0.00001)
assert math.isclose(stages[2][1], 0.692505, rel_tol=0.00001)
assert math.isclose(stages[3][0], 0.447795, rel_tol=0.00001)

# no layers: just the inputs
assert forward_all([0.5, -0.5], []) == [[0.5, -0.5]]

# the last stage is the same as forward()
assert forward_all([1, 2], deepNetwork)[-1] == forward([1, 2], deepNetwork)

# doesn't change the caller's list
original = [0, 1]
forward_all(original, xorNetwork)
assert original == [0, 1]

#tests output blame function
blame = output_blame([0.2, 0.9], [0, 1])
assert len(blame) == 2
assert math.isclose(blame[0], 0.064, rel_tol=0.0001)
assert math.isclose(blame[1], -0.018, rel_tol=0.0001)

try:
    output_blame([0.2, 0.9, 0.1], [0, 1])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass

#tests layer gradient function
wg, bg = layer_gradients([0.645656, 0.524979], [-0.204941])   # output layer
assert math.isclose(wg[0][0], -0.132322, rel_tol=0.0001)
assert math.isclose(wg[0][1], -0.107590, rel_tol=0.0001)
assert math.isclose(bg[0], -0.204941, rel_tol=0.0001)

wg, bg = layer_gradients([1, 0], [-0.046887, 0.051107])        # hidden layer
assert math.isclose(wg[0][0], -0.046887, rel_tol=0.0001)
assert math.isclose(wg[0][1], 0.0, abs_tol=1e-8)
assert math.isclose(wg[1][0], 0.051107, rel_tol=0.0001)
assert math.isclose(bg[1], 0.051107, rel_tol=0.0001)

#pass blame back tests

# smallNetwork: one output neuron, two hidden neurons
newBlame = pass_blame_back([-0.204941], [[1.0, -1.0]], [0.645656, 0.524979])
assert len(newBlame) == 2
assert math.isclose(newBlame[0], -0.046887, rel_tol=0.0001)
assert math.isclose(newBlame[1], 0.051107, rel_tol=0.0001)

# one output neuron, one hidden neuron
newBlame = pass_blame_back([-0.264296], [[-1]], [0.622459])
assert len(newBlame) == 1
assert math.isclose(newBlame[0], 0.062111, rel_tol=0.0001)

# two neurons in this layer, three inputs: the inner sum has two terms
newBlame = pass_blame_back([0.5, -0.25], [[1, 2, 3], [4, -1, 0.5]], [0.2, 0.5, 0.9])
assert len(newBlame) == 3
assert math.isclose(newBlame[0], -0.08, rel_tol=0.0001)
assert math.isclose(newBlame[1], 0.3125, rel_tol=0.0001)
assert math.isclose(newBlame[2], 0.12375, rel_tol=0.0001)

# two paths that cancel out
newBlame = pass_blame_back([0.1, 0.1], [[1, -1], [-1, 1]], [0.3, 0.7])
assert math.isclose(newBlame[0], 0.0, abs_tol=1e-8)
assert math.isclose(newBlame[1], 0.0, abs_tol=1e-8)

# zero weights: no connection, so no blame
newBlame = pass_blame_back([0.3], [[0, 0]], [0.5, 0.5])
assert newBlame == [0.0, 0.0]

#diffent lengths raises value error
try:
    pass_blame_back([0.1, 0.1, 0.1], [[1, -1], [-1, 1]], [0.3, 0.7])
    assert False, "expected ValueError but nothing was raised"
except ValueError:
    pass


#backprop tests

chainNetwork = [([[0.5]], [0]), ([[-1]], [0.5])]
grads = backprop([1], [1], chainNetwork)
assert len(grads) == 2
assert math.isclose(grads[1][0][0][0], -0.164514, rel_tol=0.0001)   # dL/dw2
assert math.isclose(grads[1][1][0], -0.264296, rel_tol=0.0001)      # dL/db2
assert math.isclose(grads[0][0][0][0], 0.062111, rel_tol=0.0001)    # dL/dw1
assert math.isclose(grads[0][1][0], 0.062111, rel_tol=0.0001)       # dL/db1


smallNetwork = [
    ([[0.5, -0.3], [0.2, 0.8]], [0.1, -0.1]),
    ([[1.0, -1.0]], [0.2]),
]
grads = backprop([1, 0], [1], smallNetwork)
assert math.isclose(grads[1][0][0][0], -0.132322, rel_tol=0.0001)
assert math.isclose(grads[1][0][0][1], -0.107590, rel_tol=0.0001)
assert math.isclose(grads[1][1][0], -0.204941, rel_tol=0.0001)
assert math.isclose(grads[0][0][0][0], -0.046887, rel_tol=0.0001)
assert math.isclose(grads[0][0][0][1], 0.0, abs_tol=1e-8)
assert math.isclose(grads[0][0][1][0], 0.051107, rel_tol=0.0001)
assert math.isclose(grads[0][0][1][1], 0.0, abs_tol=1e-8)
assert math.isclose(grads[0][1][0], -0.046887, rel_tol=0.0001)
assert math.isclose(grads[0][1][1], 0.051107, rel_tol=0.0001)


for L in range(len(smallNetwork)):
    assert len(grads[L][0]) == len(smallNetwork[L][0])
    assert len(grads[L][1]) == len(smallNetwork[L][1])
    for j in range(len(smallNetwork[L][0])):
        assert len(grads[L][0][j]) == len(smallNetwork[L][0][j])

grads = backprop([1, 2], [1], deepNetwork)
assert len(grads) == 3
assert math.isclose(grads[2][0][0][0], -0.241404, rel_tol=0.0001)
assert math.isclose(grads[2][1][0], -0.273092, rel_tol=0.0001)
assert math.isclose(grads[1][0][1][0], 0.046919, rel_tol=0.0001)
assert math.isclose(grads[1][1][1], 0.174458, rel_tol=0.0001)
assert math.isclose(grads[0][0][0][1], -0.090631, rel_tol=0.0001)
assert math.isclose(grads[0][0][2][0], 0.012435, rel_tol=0.0001)
assert math.isclose(grads[0][1][1], -0.005882, rel_tol=0.0001)

oneLayer = [([[0.3, 0.1]], [0.2])]
grads = backprop([1, -2], [0], oneLayer)
oldW, oldB = gradients([1, -2], [0.3, 0.1], 0.2, 0)
assert math.isclose(grads[0][0][0][0], oldW[0], rel_tol=0.00001)
assert math.isclose(grads[0][0][0][1], oldW[1], rel_tol=0.00001)
assert math.isclose(grads[0][1][0], oldB, rel_tol=0.00001)

#update_network tests
smallNetwork = [
    ([[0.5, -0.3], [0.2, 0.8]], [0.1, -0.1]),
    ([[1.0, -1.0]], [0.2]),
]
grads = backprop([1, 0], [1], smallNetwork)
newNetwork = update_network(smallNetwork, grads, 0.5)

# layer 0 (hidden)
assert math.isclose(newNetwork[0][0][0][0], 0.523444, rel_tol=0.00001)
assert math.isclose(newNetwork[0][0][0][1], -0.3, rel_tol=0.00001)
assert math.isclose(newNetwork[0][0][1][0], 0.174446, rel_tol=0.00001)
assert math.isclose(newNetwork[0][0][1][1], 0.8, rel_tol=0.00001)
assert math.isclose(newNetwork[0][1][0], 0.123444, rel_tol=0.00001)
assert math.isclose(newNetwork[0][1][1], -0.125554, rel_tol=0.00001)
# layer 1 (output)
assert math.isclose(newNetwork[1][0][0][0], 1.066161, rel_tol=0.00001)
assert math.isclose(newNetwork[1][0][0][1], -0.946205, rel_tol=0.00001)
assert math.isclose(newNetwork[1][1][0], 0.302471, rel_tol=0.00001)

# the original network is unchanged
assert smallNetwork[0][0][0] == [0.5, -0.3]
assert smallNetwork[1][1] == [0.2]

# the update actually helps: the loss goes down
before = (forward([1, 0], smallNetwork)[0] - 1) ** 2
after = (forward([1, 0], newNetwork)[0] - 1) ** 2
assert after < before

#blank_network tests

# right shape at every level, all zeros (layer sizes 3, 2, 1)
assert blank_network(deepNetwork) == [
    ([[0, 0], [0, 0], [0, 0]], [0, 0, 0]),
    ([[0, 0, 0], [0, 0, 0]], [0, 0]),
    ([[0, 0]], [0]),
]

# no layers
assert blank_network([]) == []

# every slot is its own list: changing one doesn't change the others
b = blank_network(smallNetwork)
b[0][0][0][0] = 5
assert b[0][0][1][0] == 0
assert b[1][0][0][0] == 0

# the network passed in is unchanged
assert smallNetwork[0][0][0] == [0.5, -0.3]

#add_networks tests
A = [([[1, 2], [3, 4]], [0.5, -0.5]), ([[1, -1]], [2])]
B = [([[10, 20], [30, 40]], [1, 1]), ([[0.5, 0.5]], [-2])]

# adds matching slots
assert add_networks(A, B) == [([[11, 22], [33, 44]], [1.5, 0.5]), ([[1.5, -0.5]], [0])]

# adding zeros changes nothing (catches wrong loop lengths: sizes 3, 2, 1)
assert add_networks(deepNetwork, blank_network(deepNetwork)) == deepNetwork

# neither input is changed
assert A == [([[1, 2], [3, 4]], [0.5, -0.5]), ([[1, -1]], [2])]
assert B == [([[10, 20], [30, 40]], [1, 1]), ([[0.5, 0.5]], [-2])]

#divideNetworkByInputs tests

# divide by 2 (a list of 2 samples)
assert divide_network_by_inputs(A, [[0], [0]]) == [([[0.5, 1], [1.5, 2]], [0.25, -0.25]), ([[0.5, -0.5]], [1])]

# divide by 1: unchanged
assert divide_network_by_inputs(A, [[0]]) == A

# the average of two identical networks is that network
assert divide_network_by_inputs(add_networks(A, A), [[0], [0]]) == A

#train_network tests
xorStart = [
    ([[0.5, -0.4], [-0.3, 0.6]], [0.1, -0.2]),
    ([[0.7, -0.5]], [0.05]),
]
xorInputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
xorTargetLists = [[0], [1], [1], [0]]

smallNetwork = [
    ([[0.5, -0.3], [0.2, 0.8]], [0.1, -0.1]),
    ([[1.0, -1.0]], [0.2]),
]
trained = train_network([[1, 0]], [[1]], smallNetwork, 0.5, 1)
assert math.isclose(trained[0][0][0][0], 0.523444, rel_tol=0.00001)
assert math.isclose(trained[0][1][1], -0.125554, rel_tol=0.00001)
assert math.isclose(trained[1][0][0][1], -0.946205, rel_tol=0.00001)
assert math.isclose(trained[1][1][0], 0.302471, rel_tol=0.00001)

trained = train_network(xorInputs, xorTargetLists, xorStart, 1, 1)
expectedW0 = [[0.496578, -0.401244], [-0.297653, 0.601079]]
expectedB0 = [0.095160, -0.196576]
expectedW1 = [[0.686529, -0.509980]]
expectedB1 = [0.027229]
for j in range(2):
    for i in range(2):
        assert math.isclose(trained[0][0][j][i], expectedW0[j][i], rel_tol=0.0001)
    assert math.isclose(trained[0][1][j], expectedB0[j], rel_tol=0.0001)
for i in range(2):
    assert math.isclose(trained[1][0][0][i], expectedW1[0][i], rel_tol=0.0001)
assert math.isclose(trained[1][1][0], expectedB1[0], rel_tol=0.0001)

trained = train_network(xorInputs, xorTargetLists, xorStart, 1, 1000)
preds = [forward(x, trained)[0] for x in xorInputs]
expected = [0.503836, 0.485346, 0.514864, 0.495416]
for p, e in zip(preds, expected):
    assert math.isclose(p, e, abs_tol=0.001)

trained = train_network(xorInputs, xorTargetLists, xorStart, 1, 5000)
preds = [forward(x, trained)[0] for x in xorInputs]
expected = [0.035311, 0.968992, 0.969990, 0.031651]
for p, e in zip(preds, expected):
    assert math.isclose(p, e, rel_tol=0.0001)
assert math.isclose(mse(preds, [0, 1, 1, 0]), 0.001028, rel_tol=0.001)

trained = train_network(xorInputs, xorTargetLists, xorStart, 5, 1000)
preds = [forward(x, trained)[0] for x in xorInputs]
expected = [0.035300, 0.968996, 0.970000, 0.031648]
for p, e in zip(preds, expected):
    assert math.isclose(p, e, rel_tol=0.0001)

train_network(xorInputs, xorTargetLists, xorStart, 1, 5)
assert xorStart[0][0] == [[0.5, -0.4], [-0.3, 0.6]]
assert xorStart[1][1] == [0.05]