import math


#calculates the weighted sum of inputs vs weights + bias
def weighted_sum(inputs,weights,bias):
    dotProduct = 0
    if(len(inputs) != len(weights)):
        errTxt = f"Input weight mismatch, {len(inputs)} inputs, {len(weights)} weights"
        raise ValueError(errTxt)
    for currInput, weight in zip(inputs, weights):
        dotProduct += currInput * weight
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
    for prediction, target in zip(predictions,targets):
        squareSum += math.pow((prediction - target), 2)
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

#completes one training step for a neuron, works out new weights and bias
def train_step(inputs, weights, bias, target, learning_rate):
    newWeights = list(weights)
    newBias = bias
    weightGradients, biasGradient = gradients(inputs, weights, bias, target)
    newBias -= (learning_rate * biasGradient)
    for i in range(len(newWeights)):
        newWeights[i] -= (learning_rate * weightGradients[i])
    return newWeights, newBias

#completes epochs training steps for a neuron, returns new weights and bias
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

#takes inputs weights and bias and returns the sigmoid of the weighted sum
def neuron(inputs, weights, bias):
    z = weighted_sum(inputs,weights,bias)
    return sigmoid(z)

#returns predictions for a layer of weights and biases
def layer(inputs, weightLists, biasLists):
    if(len(weightLists) != len(biasLists)):
        errTxt = f"Number of weights and biases don't match, {len(weightLists)} weights, {len(biasLists)} biases"
        raise ValueError(errTxt)
    predictions = []
    for weight, bias in zip(weightLists, biasLists):
        predictions.append(neuron(inputs, weight, bias))
    return predictions

#forward propogation of inputs through a network, returning output of all stages
def forward_all(inputs, network):
    stages = [list(inputs)]
    for i in range(len(network)):
        currentWeights = network[i][0]
        currentBiases = network[i][1]
        stages.append(layer(stages[i],currentWeights, currentBiases))
    return stages

#forward propogation of inputs through a network, returning the final output
def forward(inputs, network):
    finalOutput = forward_all(inputs,network)
    return finalOutput[-1]  
    
def output_blame(outputs,targets):
    blameList = []
    if(len(outputs) != len(targets)):
        errTxt = f"Output and target lengths don't match, {len(outputs)} outputs, {len(targets)} targets"
        raise ValueError(errTxt)
    for target, output in zip(targets, outputs):
            aDeriv = sigmoid_derivative(output)
            #dL/dz_k = 2(a_k − t_k) × a_k(1 − a_k)
            dLdZ = ((2*(output - target)) * aDeriv)
            blameList.append(dLdZ)
    return blameList

def layer_gradients(layerInputs, blame):
    weightGradientLists = []
    biasGradients = []
    for neuronBlame in blame:
        weightGradientLists.append([neuronBlame * value for value in layerInputs])
        biasGradients.append(neuronBlame)
    return weightGradientLists, biasGradients

def pass_blame_back(blameList, weightLists, layerInputs):
    result = []
    if(len(blameList) != len(weightLists)):
            errTxt = f"Blame list and weight list lengths don't match, {len(blameList)} blames, {len(weightLists)} weights"
            raise ValueError(errTxt)
    for i in range(len(layerInputs)):
        total = 0
        for curr_blame, weights in zip(blameList, weightLists):
            total += curr_blame * weights[i]
        result.append(total * (layerInputs[i] * (1 - layerInputs[i])))
    return result

def backprop(inputs, targets, network):
    stages = forward_all(inputs, network)
    blame = output_blame(stages[-1], targets)
    grads = []
    for L in range(len(network) - 1, -1, -1):
        grads.append(layer_gradients(stages[L], blame))
        if L != 0:
            blame = pass_blame_back(blame, network[L][0], stages[L])
    forwardNetwork = list(reversed(grads))
    return forwardNetwork

def update_network(network, grads, learning_rate):
    newNetwork = []
    for L in range(len(network)):
        currentLayerWeights = []
        currentLayerBias = []
        for j in range(len(network[L][0])):
            currentNeuronWeights = []
            for i in range(len(network[L][0][j])):
                currentNeuronWeights.append(network[L][0][j][i] - (learning_rate * grads[L][0][j][i]))
            currentLayerWeights.append(currentNeuronWeights)
        for j in range(len(network[L][1])):
            currentLayerBias.append(network[L][1][j] - (learning_rate * grads[L][1][j]))
        newNetwork.append((currentLayerWeights, currentLayerBias))
    return newNetwork

def blank_network(network):
    blankNetwork = []
    for weights, biases in network:
        blank_weights = []
        for neuron in weights:
            blank_neuron = []
            for weight in neuron:
                blank_neuron.append(0)
            blank_weights.append(blank_neuron)
        blank_biases = []
        for bias in biases:
            blank_biases.append(0)
        blankNetwork.append((blank_weights, blank_biases))
    return blankNetwork

def add_networks(network1, network2):
    addedNetwork = blank_network(network1)
    for L in range(len(network1)):
        for j in range(len(network1[L][0])):
            for i in range(len(network1[L][0][j])):
                addedNetwork[L][0][j][i] = network1[L][0][j][i] + network2[L][0][j][i]
        for j in range(len(network1[L][1])):
            addedNetwork[L][1][j] = network1[L][1][j] + network2[L][1][j]
    return addedNetwork

def divide_network_by_inputs(network, inputs):
    dividedNetwork = blank_network(network)
    for L in range(len(network)):
        for j in range(len(network[L][0])):
            for i in range(len(network[L][0][j])):
                dividedNetwork[L][0][j][i] = network[L][0][j][i] / len(inputs)
        for j in range(len(network[L][1])):
            dividedNetwork[L][1][j] = network[L][1][j] / len(inputs)
    return dividedNetwork


def train_network(all_inputs, all_targets, network, learning_rate, epochs):
    newNetwork = list(network)
    for epoch in range(epochs):
        new_grads = blank_network(network)
        for inputNum in range(len(all_inputs)):
            grads = backprop(all_inputs[inputNum], all_targets[inputNum], newNetwork)
            new_grads = add_networks(new_grads, grads)
        new_grads = divide_network_by_inputs(new_grads, all_inputs)
        newNetwork = update_network(newNetwork, new_grads, learning_rate)  
    return newNetwork
