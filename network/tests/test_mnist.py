import numpy as np
from network.mnist import load, one_hot, accuracy

# one_hot
assert np.array_equal(one_hot(np.array([2, 0]), 3), [[0, 0, 1], [1, 0, 0]])
assert np.array_equal(one_hot(np.array([1, 1, 3]), 4),
                      [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
assert one_hot(np.array([2, 0]), 10).shape == (2, 10)

# load: split name, number of images, first five labels
cases = [
    ("train", 60000, [5, 0, 4, 1, 9]),
    ("test", 10000, [7, 2, 1, 0, 4]),
]

for split, count, first_labels in cases:
    inputs, targets = load("data/mnist.npz", split)
    assert inputs.shape == (count, 784)
    assert targets.shape == (count, 10)
    assert inputs.min() == 0.0 and inputs.max() == 1.0
    assert np.all(targets.sum(axis=1) == 1)
    assert np.array_equal(targets[:5].argmax(axis=1), first_labels)

    # each image is still in one piece: row 14 of image 0 is pixels 392 to 419
    original = np.load("data/mnist.npz")[f"x_{split}"]
    assert np.allclose(inputs[0, 392:420] * 255, original[0, 14])

outputs = np.array([
    [0.7, 0.2, 0.1],
    [0.1, 0.3, 0.6]
])

targets = np.array([[1, 0, 0], [0, 1, 0]])
assert np.isclose(accuracy(outputs, targets), 0.5)

targets = np.array([[1, 0, 0], [0, 0, 1]])
assert np.isclose(accuracy(outputs, targets), 1.0)