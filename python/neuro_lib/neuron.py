from math import exp


def sigmoid(n):
    return 1/(1+exp(-n))

def sigmoid_derivative(n):
    return n*(1-n)

class Neuron:
    value: float
    def __init__(self):
        self.inputs = []
        self.value = 0
        self.bias = 0
    def add_input(self, new_input):
        self.inputs.append(new_input)
    def activate(self):
        return sigmoid(sum([inp.root.value*inp.root.weight for inp in self.inputs]))