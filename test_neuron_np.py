import numpy as np
import math
from neuron_np import sigmoid
from neuron import sigmoid as list_sigmoid
#from neuron_np import sigmoi

#numpy sigmoid tests

# 1. the basics
assert math.isclose(sigmoid(np.array([0.0]))[0], 0.5)

# 2. matches the old sigmoid on a spread of values, keeping the order and length
zs = np.array([-50, -10, -2, -1, -0.5, 0, 0.5, 1, 2, 10, 50])
out = sigmoid(zs)
assert out.shape == zs.shape
expected = np.array([list_sigmoid(z) for z in zs])
assert np.allclose(out, expected)
 
# 3. extreme values: right answers AND no overflow along the way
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

# 7. works on a 2-D array (you'll need this for mini-batches later)
grid = np.array([[0.0, 1.0, -1.0], [2.0, -2.0, 0.0]])
out = sigmoid(grid)
assert out.shape == (2, 3)
assert np.allclose(out[1], [list_sigmoid(2), list_sigmoid(-2), 0.5])