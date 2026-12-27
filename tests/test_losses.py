import numpy as np
from losses import MSE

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