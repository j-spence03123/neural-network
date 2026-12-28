from neural_network import Network
from mnist import load, accuracy
from activations import Sigmoid, Softmax
from train import train
from losses import Cross_Entropy
from layers import Dense
import numpy as np

def save(network):
    np.savez("data/weights.npz", hidden_weights=network.layers[0].weights, hidden_biases=network.layers[0].biases, output_weights=network.layers[1].weights, output_biases=network.layers[1].biases)

def load_weights():
    weights = np.load("data/weights.npz")
    rng = np.random.default_rng(0)
    network = Network(
            [Dense(784, 64, Sigmoid(), rng), 
             Dense(64, 10, Softmax(), rng)])
    network.layers[0].weights = weights["hidden_weights"]
    network.layers[0].biases = weights["hidden_biases"]
    network.layers[1].weights = weights["output_weights"]
    network.layers[1].biases = weights["output_biases"]
    return network

def main():
    train_inputs, train_targets = load("data/mnist.npz", "train")
    test_inputs, test_targets = load("data/mnist.npz", "test")
    rng = np.random.default_rng(0)
    mnist_network = load_weights()
    predictions = mnist_network.forward(test_inputs)
    print(accuracy(predictions, test_targets))
    loss_list = train(train_inputs, train_targets, mnist_network, 0.5, 5, 32, rng, Cross_Entropy())
    print(loss_list)
    new_test_predictions = mnist_network.forward(test_inputs)
    new_train_predictions = mnist_network.forward(train_inputs)
    print(accuracy(new_train_predictions, train_targets))
    print(accuracy(new_test_predictions, test_targets))
    save(mnist_network)

if __name__ == "__main__":
    main()