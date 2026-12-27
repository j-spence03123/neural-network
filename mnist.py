import numpy as np

def one_hot(labels, num_classes):
    return np.eye(num_classes)[labels]

def load(file, split):
    file = np.load(file)
    images = file[f"x_{split}"]
    labels = file[f"y_{split}"]
    flat_images = (images.reshape(len(images), -1) /255)
    target_rows = one_hot(labels, 10)
    return flat_images, target_rows