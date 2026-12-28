from neural_network import Network
from mnist import load, accuracy
from activations import Sigmoid, Softmax
from train import train
from losses import Cross_Entropy
from layers import Dense
import numpy as np


def main():
    train_inputs, train_targets = load("data/mnist.npz", "train")
    test_inputs, test_targets = load("data/mnist.npz", "test")
    rng = np.random.default_rng(0)
    mnist_network = Network([Dense(784,64,Sigmoid(), rng), Dense(64, 10, Softmax(), rng)])
    predictions = mnist_network.forward(test_inputs)
    print(accuracy(predictions, test_targets))
    loss_list = train(train_inputs, train_targets, mnist_network, 0.5, 5, 32, rng, Cross_Entropy())
    print(loss_list)
    new_predictions = mnist_network.forward(test_inputs)
    print(accuracy(new_predictions, test_targets))

main()