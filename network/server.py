import numpy as np
from network.train_mnist import build_network, WEIGHTS_PATH
from network.save import load_weights
from network.center import center
from flask import Flask, request
from waitress import serve

app = Flask(__name__, static_folder="../web/dist", static_url_path="/")
network = build_network()
load_weights(network, WEIGHTS_PATH)

@app.route("/")
def home():
    return app.send_static_file("index.html")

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
    serve(app, host="127.0.0.1", port=5000, threads=1)