import numpy as np
import os

def save_weights(network, filepath):
    data = {}
    for i, layer in enumerate(network.layers):
        data[f"layer{i}_weights"] = layer.weights
        data[f"layer{i}_biases"] = layer.biases

    np.savez(filepath, **data)
    return True

def load_weights(network, filepath):
    if not os.path.exists(filepath):
        return False
    else:
        weights = np.load(filepath)
        for i, layer in enumerate(network.layers):
            network.layers[i].weights = weights[f"layer{i}_weights"]
            network.layers[i].biases = weights[f"layer{i}_biases"]
        return True
