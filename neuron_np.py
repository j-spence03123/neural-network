import numpy as np 
import math

def sigmoid(array_of_zs):
    result = np.empty_like(array_of_zs, dtype=float)
    neg = array_of_zs < 0
    result[neg] = np.exp(array_of_zs[neg]) / (np.exp(array_of_zs[neg]) + 1)
    result[array_of_zs >= 0] = 1/(1 + np.exp(-array_of_zs[array_of_zs >= 0]))
    return result

def layer(inputs, weight_lists, bias_lists):
    if(len(weight_lists) != len(bias_lists)):
        errTxt = f"Number of weights and biases don't match, {len(weight_lists)} weights, {len(bias_lists)} biases"
        raise ValueError(errTxt)
    dot_product = (inputs @ weight_lists.T) + bias_lists
    predictions = sigmoid(dot_product)
    return predictions

def forward_all(inputs, network):
    stages = [np.array(inputs)]
    for weights, biases in network:
        stages.append(layer(stages[-1], weights, biases))
    return stages

def forward(inputs, network):
    final_output = forward_all(inputs,network)
    return final_output[-1]

def output_blame(outputs,targets):
    if(outputs.shape != targets.shape):
        errTxt = f"Output and target lengths don't match, {len(outputs)} outputs, {len(targets)} targets"
        raise ValueError(errTxt)
    a = np.array(outputs)
    sig_derivative = a * (1-a)
    return ((2*(outputs - targets)) * sig_derivative)

def layer_gradients(layer_inputs, blame):
    weight_gradient_lists = np.outer((blame), (layer_inputs))
    bias_gradient_lists = blame
    return weight_gradient_lists, bias_gradient_lists

def layer_gradients_batch(layer_inputs, blame):
    weight_gradient_lists = blame.T @ layer_inputs
    bias_gradient_lists = np.sum(blame, axis=0)
    return weight_gradient_lists, bias_gradient_lists

def pass_blame_back(blame_list, weight_lists, layer_inputs):
    if(len(blame_list) != len(weight_lists)):
        errTxt = f"Blame list and weight list shape don't match, {blame_list.shape} blames, {blame_list.shape} weights"
        raise ValueError(errTxt)
    total = weight_lists.T @ blame_list
    deriv = layer_inputs * (1 - layer_inputs)
    return total * deriv

def pass_blame_back_batch(blame_list, weight_lists, layer_inputs):
    total = blame_list @ weight_lists
    deriv = layer_inputs * (1 - layer_inputs)
    return total * deriv

def backprop(inputs, targets, network):
    stages = forward_all(inputs, network)
    blame = output_blame(stages[-1], targets)
    grads = []
    for L in range(len(network) - 1, -1, -1):
        grads.append(layer_gradients(stages[L], blame))
        if L != 0:
            blame = pass_blame_back(blame, network[L][0], stages[L])
    forward_network = list(reversed(grads))
    return forward_network

def backprop_batch(inputs, targets, network):
    stages = forward_all(inputs, network)
    blame = output_blame(stages[-1], targets)
    grads = []
    for L in range(len(network) - 1, -1, -1):
        grads.append(layer_gradients_batch(stages[L], blame))
        if L != 0:
            blame = pass_blame_back_batch(blame, network[L][0], stages[L])
    forward_network = list(reversed(grads))
    return forward_network

def update_network(network, grads, learning_rate):
    new_network = []
    for network_layer, grad_layer in zip(network, grads):
        current_layer_weights = (network_layer[0] - (learning_rate * grad_layer[0]))
        current_layer_bias = (network_layer[1] - (learning_rate * grad_layer[1]))
        new_network.append((current_layer_weights, current_layer_bias))
    return new_network

def blank_network(network):
    result = []
    for net_layer in network:
        weight_layer = np.zeros_like(net_layer[0])
        bias_layer = np.zeros_like(net_layer[1])
        result.append((weight_layer, bias_layer))
    return result

def add_networks(network1, network2):
    result = []
    for net1_layer, net2_layer in zip(network1, network2):
        added_layer_weights = net1_layer[0] + net2_layer[0]
        added_layer_bias = net1_layer[1] + net2_layer[1]
        result.append((added_layer_weights, added_layer_bias))
    return result

def train_network(all_inputs, all_targets, network, learning_rate, epochs):
    new_network = list(network)
    for epoch in range(epochs):
        new_grads = blank_network(network)
        for curr_input, target in zip(all_inputs, all_targets):
            grads = backprop(curr_input, target, new_network)
            new_grads = add_networks(new_grads, grads)
        new_network = update_network(new_network, new_grads, (learning_rate/len(all_inputs)))
    return new_network

def train_network_batch(all_inputs, all_targets, network, learning_rate, epochs):
    new_network = list(network)
    for epoch in range(epochs):
        grads = backprop_batch(all_inputs, all_targets, new_network)
        new_network = update_network(new_network, grads, learning_rate/len(all_inputs))
    return new_network

def make_batches(inputs, targets, batch_size):
    for i in range(0, len(inputs), batch_size):
        yield inputs[i:i + batch_size], targets[i:i + batch_size]

def shuffle_data(inputs, targets, rng):
    indexes = rng.permutation(len(inputs))
    shuffled_inputs = inputs[indexes]
    shuffled_targets = targets[indexes]
    return shuffled_inputs, shuffled_targets

def train_mini_batches(all_inputs, all_targets, network, learning_rate, epochs, batch_size, rng):
    new_network = list(network)
    for epoch in range(epochs):
        shuffled_inputs, shuffled_targets = shuffle_data(all_inputs, all_targets, rng)
        for inputs, targets in make_batches(shuffled_inputs, shuffled_targets, batch_size):
            grads = backprop_batch(inputs, targets, new_network)
            new_network = update_network(new_network, grads, learning_rate/len(inputs))
    return new_network

def init_network(layer_sizes, rng):
    network = []
    for L in range(1, len(layer_sizes)):
        weights = rng.normal(size=(layer_sizes[L], layer_sizes[L-1]))
        smaller_weights = weights / np.sqrt(layer_sizes[L-1])
        biases = np.zeros(layer_sizes[L])
        network.append((smaller_weights, biases))
    return network
