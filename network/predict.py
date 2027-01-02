import numpy as np
from network.train_mnist import build_network, DATA_PATH, WEIGHTS_PATH
from network.save import load_weights
from network.mnist import load

images, targets = load(DATA_PATH, "test")
one_image = images[1:2]

def main():
    network = build_network()
    load_weights(network, WEIGHTS_PATH)
    print(np.argmax(network.forward(one_image)))
    print(np.argmax(targets[1]))

if __name__ == "__main__":
    main()