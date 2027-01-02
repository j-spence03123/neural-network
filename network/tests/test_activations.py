import numpy as np
from network.activations import Softmax

np.seterr(over="raise", invalid="raise")   # turn overflow and nan into errors

softmax = Softmax()
row = [0.09003057, 0.24472847, 0.66524096]   # softmax of [1, 2, 3]
third = [1/3, 1/3, 1/3]

cases = [
    ([[1.0, 2.0, 3.0]], [row]),
    # two samples: each row gets its own max and its own total
    ([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], [row, third]),
    # big numbers: same gaps as [1, 2, 3], so same answer
    ([[1000.0, 1001.0, 1002.0]], [row]),
    # square batch: catches a wrong axis or missing keepdims
    ([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1000.0, 1001.0, 1002.0]], [row, third, row]),
    # one huge value takes everything
    ([[5.0, 900.0, -30.0]], [[0.0, 1.0, 0.0]]),
    # two outputs, from your hand calculation
    ([[0.0, 1.0], [2.0, 3.0]], [[0.26894142, 0.73105858], [0.26894142, 0.73105858]]),
]

for z, expected in cases:
    z = np.array(z)
    original = z.copy()
    result = softmax.forward(z)
    assert result.shape == z.shape
    assert np.allclose(result, expected)
    assert np.allclose(result.sum(axis=1), 1)
    assert np.array_equal(z, original)   # input not changed

# backward hands the gradient back unchanged (cross-entropy already covers softmax)
z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
grad = np.array([[0.1, 0.2, -0.3], [-0.4, 0.2, 0.2]])
assert np.array_equal(softmax.backward(z, softmax.forward(z), grad), grad)