import numpy as np
from network.train_mnist import build_network, DATA_PATH, WEIGHTS_PATH
from network.save import load_weights
from network.mnist import load
from network.center import center
from flask import Flask, request

app = Flask(__name__)
network = build_network()
load_weights(network, WEIGHTS_PATH)
images, targets = load(DATA_PATH, "test")


@app.route("/api/digit")
def digit():
    one_image = images[0:1]
    probabilities = network.forward(one_image)
    answer = np.argmax(probabilities)
    return {"digit": int(answer)}

@app.route("/api/predict", methods=["POST"])
def predict():
    pixels = request.get_json()["pixels"]
    grid = np.array(pixels).reshape(28, 28)
    centered = center(grid)
    one_image = centered.reshape(1, 784)
    probabilities  = network.forward(one_image)
    answer = np.argmax(probabilities)
    return {"digit": int(answer), "probabilities": probabilities[0].tolist()}

if __name__ == "__main__":
    app.run(port=5000, debug=True)