import numpy as np
from network.losses import MSE, Cross_Entropy

outputs = np.array([[0.8, 0.3], [0.5, 0.5], [0.1, 0.9], [0.6, 0.2]])
targets = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
mse = MSE()

assert np.isclose(mse.forward(outputs, targets), 0.2125)
assert np.allclose(mse.backward(outputs, targets),
                   [[-0.1, 0.15], [0.25, -0.25], [0.05, -0.05], [-0.2, 0.1]])

# (4,) targets with (4, 1) outputs must be rejected
for method in (mse.forward, mse.backward):
    try:
        method(np.full((4, 1), 0.5), np.array([0.0, 1.0, 1.0, 0.0]))
        assert False, "expected ValueError but nothing was raised"
    except ValueError:
        pass

#loss is correct
cross_entropy = Cross_Entropy()
outputs = np.array([[0.1, 0.5, 0.4]])
targets = np.array([[0, 0, 1]])
assert np.isclose(cross_entropy.forward(outputs, targets), 0.916291)

outputs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
targets = np.array([[1, 0, 0], [0, 1, 0]])
assert np.isclose(cross_entropy.forward(outputs, targets), 1.329630)

outputs = np.array([[1, 0, 0]])
targets = np.array([[0, 1, 0]])
assert np.isclose(cross_entropy.forward(outputs, targets), 27.631021)

#returns 0 when correct
outputs = np.array([[0, 1, 0]])
targets = np.array([[0, 1, 0]])
assert np.isclose(cross_entropy.forward(outputs, targets), 0)

# softmax outputs for z = [[1, 2, 3], [0, 0, 0]]
outputs = np.array([[0.09003057, 0.24472847, 0.66524096], [1/3, 1/3, 1/3]])
targets = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
grad = cross_entropy.backward(outputs, targets)
assert grad.shape == (2, 3)
assert np.allclose(grad, [[0.04501529, 0.12236424, -0.16737952],
                          [-0.33333333, 0.16666667, 0.16666667]])

# (3,) targets with (1, 3) outputs must be rejected
for method in (cross_entropy.forward, cross_entropy.backward):
    try:
        method(np.array([[0.1, 0.5, 0.4]]), np.array([0.0, 0.0, 1.0]))
        assert False, "expected ValueError but nothing was raised"
    except ValueError:
        pass