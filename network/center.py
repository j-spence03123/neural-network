import numpy as np

def find_center(image):
    rows, cols = np.indices(image.shape)
    total = np.sum(image)
    row = np.sum(rows * image)/total
    col = np.sum(cols * image)/total
    return row, col

def center(image):
    if np.sum(image) == 0:
        return image
    row, col = find_center(image)
    down = round(14 - row)
    across = round(14 - col)
    return np.roll(image, (down, across), axis = (0,1))