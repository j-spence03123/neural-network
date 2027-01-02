# Handwritten digit recogniser

**[Try it live](https://digits.jasonspence.dev/)**

A handwritten digit recogniser built from scratch with Python and Numpy, no PyTorch or TensorFlow - I wrote layers, backpropagation, training loop etc. myself. TypeScript + React for the website. Achieves 97%+ accuracy on MNIST test images.

![Drawing a digit and seeing the prediction](images/screenshot.png)

## How it works
From drawing, the pathway is: 

1. Zoom into number
2. Shrink drawing to 28x28 (MNIST sizing for network)
3. Convert drawing to numbers
4. POST drawing numbers to python network
5. Center drawn number
6. Network runs prediction through network with trained weights
7. Network returns predicted number + probabilities of all numbers
8. Website writes predicted number + probability % for each number

## What I learned
I learned the math behind neural networks, and how they are written in code. My biggest challenge was working backpropagation through an arbitrary number of layers, because the math and code can become complex.
The network was trained on MNIST with consistent number sizes and centering, so when I first loaded the network anything not drawn like it was inaccurate. I fixed it by centering and resizing the images before passing it to the network. After fixing I went from 0/3 on small drawings to 3/3.

## How to run it
1. Install requirements:
```
python -m pip install -r requirements.txt
```
2. Make a `data` folder in `network/`, then download the [MNIST data](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and save it as `network/data/mnist.npz`.
3. Train the network:
```
python -m network.train_mnist
```
4. Build the website:
```
cd web
npm install
npm run build
cd ..
```
5. Start the server: 
```
python -m network.server
```
6. Then open http://localhost:5000 and draw a digit.
