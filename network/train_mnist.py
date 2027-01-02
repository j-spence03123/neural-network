from network.neural_network import Network
from network.mnist import load, accuracy
from network.activations import Sigmoid, Softmax
from network.train import train
from network.losses import Cross_Entropy
from network.layers import Dense
from network.save import load_weights, save_weights
import numpy as np

DATA_PATH = "network/data/mnist.npz"
WEIGHTS_PATH = "network/data/weights.npz"

def build_network():
    rng = np.random.default_rng(0)
    network = Network(
        [Dense(784, 64, Sigmoid(), rng), 
            Dense(64, 10, Softmax(), rng)])
    return network

def main():
    train_inputs, train_targets = load(DATA_PATH, "train")
    test_inputs, test_targets = load(DATA_PATH, "test")
    rng = np.random.default_rng(0)
    mnist_network = build_network()
    if load_weights(mnist_network, WEIGHTS_PATH):
        print("Loaded saved weights")
    else:
        print("No saved weights, starting fresh")
    predictions = mnist_network.forward(test_inputs)
    print(accuracy(predictions, test_targets))
    loss_list = train(train_inputs, train_targets, mnist_network, 0.5, 5, 32, rng, Cross_Entropy())
    print(loss_list)
    new_test_predictions = mnist_network.forward(test_inputs)
    new_train_predictions = mnist_network.forward(train_inputs)
    print(accuracy(new_train_predictions, train_targets))
    print(accuracy(new_test_predictions, test_targets))
    save_weights(mnist_network, WEIGHTS_PATH)

if __name__ == "__main__":
    main()

