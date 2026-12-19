from neuron import (weighted_sum, sigmoid, mse, neuron, gradients, sigmoid_derivative, train_step, train, layer, forward, forward_all)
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