import math

#calculates the weighted sum of inputs vs weights + bias
def weighted_sum(inputs,weights,bias):
    dotProduct = 0
    if(len(inputs) != len(weights)):
        errTxt = f"Input weight mismatch, {len(inputs)} inputs, {len(weights)} weights"
        raise ValueError(errTxt)
    for i in range(len(inputs)):
        multipliedItems = inputs[i] * weights[i]
        dotProduct += multipliedItems
    dotProduct += bias
    return dotProduct

#calculates sigmoid value for z
def sigmoid(z):
    if z < 0:
        return math.exp(z) / (math.exp(z) + 1)
    else:
        return 1/(1 + math.exp(-z))

#calculates mean squared error for predictions against targets
def mse(predictions, targets):
    squareSum = 0
    if(not predictions):
        raise ValueError("No predictions given")
    if(len(predictions) != len(targets)):
        errTxt = f"Prediction target mismatch, {len(predictions)} predictions, {len(targets)} targets"
        raise ValueError(errTxt)
    for i in range(len(predictions)):
        squareSum += math.pow((predictions[i] - targets[i]), 2)
    return (1/len(predictions))*(squareSum)

#takes a calculated sigmoid value as input and returns derivative
def sigmoid_derivative(a):
    return a * (1-a)

#calculates the bias and weight gradients
def gradients(inputs, weights, bias, target):
    z = weighted_sum(inputs,weights,bias)
    a = sigmoid(z)
    dAdZ = sigmoid_derivative(a)
    dLdZ = (2*(a-target)) * dAdZ
    weightGradients = []
    biasGradient = dLdZ
    for i in range(len(inputs)):
        weightGradients.append(dLdZ * inputs[i])
    return (weightGradients, biasGradient)

def train_step(inputs, weights, bias, target, learning_rate):
    newWeights = list(weights)
    newBias = bias
    weightGradients, biasGradient = gradients(inputs, weights, bias, target)
    newBias -= (learning_rate * biasGradient)
    for i in range(len(newWeights)):
        newWeights[i] -= (learning_rate * weightGradients[i])
    return newWeights, newBias

def train(all_inputs, targets, weights, bias, learning_rate, epochs):
    newWeights = list(weights)
    newBias = bias
    for epochNum in range(epochs):
        weightsTotal = [0] * len(weights)
        biasTotal = 0
        for inputNum in range(len(all_inputs)):
            currentGradient, currentBias = gradients(all_inputs[inputNum],newWeights,newBias, targets[inputNum])
            for i in range(len(weightsTotal)):
                    weightsTotal[i] += (currentGradient[i])
            biasTotal += currentBias
        for currentWeight in range(len(weightsTotal)):
            averageWeight = weightsTotal[currentWeight] / len(all_inputs)
            newWeights[currentWeight] -= (learning_rate * averageWeight)
        averageBias = biasTotal/len(all_inputs)
        newBias -= (averageBias * learning_rate)
                    

    return newWeights, newBias

def neuron(inputs, weights, bias):
    z = weighted_sum(inputs,weights,bias)
    return sigmoid(z)

def layer(inputs, weightLists, biasLists):
    if(len(weightLists) != len(biasLists)):
        errTxt = f"Number of weights and biases don't match, {len(weightLists)} weights, {len(biasLists)} biases"
        raise ValueError(errTxt)
    predictions = []
    for i in range(len(weightLists)):
        predictions.append(neuron(inputs,weightLists[i],biasLists[i]))
    return predictions


def forward_all(inputs, network):
    stages = [list(inputs)]
    for i in range(len(network)):
        currentWeights = network[i][0]
        currentBiases = network[i][1]
        stages.append(layer(stages[i],currentWeights, currentBiases))
    return stages

def forward(inputs, network):
    finalOutput = forward_all(inputs,network)
    return finalOutput[-1]
            
