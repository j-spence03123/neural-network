import numpy as np

def make_batches(inputs, targets, batch_size, rng):
    final_batches = []
    indexes = rng.permutation(len(inputs))
    shuffled_inputs = inputs[indexes]
    shuffled_targets = targets[indexes]
    for i in range(0, len(inputs), batch_size):
        final_batches.append((shuffled_inputs[i:i + batch_size], shuffled_targets[i:i + batch_size]))
    return final_batches

def train(inputs, targets, network, learning_rate, epochs, batch_size, rng, loss):
    loss_list = []
    for epoch in range(epochs):
        batches = make_batches(inputs, targets, batch_size, rng)
        for curr_inputs, curr_targets in batches:
            forward = network.forward(curr_inputs)
            loss_gradient = loss.backward(forward, curr_targets)
            network.backward(loss_gradient)
            network.update(learning_rate)
        loss_list.append(loss.forward(network.forward(inputs), targets))
    return loss_list
            
