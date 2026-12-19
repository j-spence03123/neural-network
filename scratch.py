from neuron import neuron

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
orPredictions = [neuron(x,[10,10],-5) for x in inputs]
nandPredictions = [neuron(x,[-10,-10],15) for x in inputs]
andInputs = [[] for x in inputs]
for i in range(len(inputs)):
    listInputs = [orPredictions[i],nandPredictions[i]]
    andInputs[i] = listInputs
andPredictions = [neuron(x,[10,10],-15) for x in andInputs]
print(andPredictions)

