import numpy as np 
import math

def sigmoid(arrayOfZs):
    return 1/(1 + np.exp(-arrayOfZs))

