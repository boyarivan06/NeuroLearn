from neuro_lib.axon import Axon
from neuro_lib.neuron import Neuron, sigmoid, sigmoid_derivative


class Net:
    def __init__(self, inputs_count, hidden_layers_count, neurons_per_layer, outputs_count=1, learning_rate=0.1):
        self.learning_rate = learning_rate
        self.inputs_count = inputs_count
        self.hidden_layers_count = hidden_layers_count
        self.outputs_count = outputs_count
        self.neurons_per_layer = neurons_per_layer
        self.layers = [[Neuron() for _ in range(inputs_count)]]
        for i in range(hidden_layers_count):
            layer = []
            for j in range(neurons_per_layer):
                n = Neuron()
                for k in range(len(self.layers[i])):
                    n.add_input(Axon(self.layers[i][k]))
                layer.append(n)
            self.layers.append(layer)
        last_layer = []
        for j in range(outputs_count):
            n = Neuron()
            for k in range(len(self.layers[-1])):
                n.add_input(Axon(self.layers[-1][k]))
            last_layer.append(n)
        self.layers.append(last_layer)

    def run(self, input_data):
        if len(input_data) != self.inputs_count:
            raise ValueError("Incorrect input data length")
        for i in range(len(input_data)):
            self.layers[0][i].value = input_data[i]
        for i in range(1, len(self.layers)):
            for j in range(len(self.layers[i])):
                neuron = self.layers[i][j]
                weighted_sum = sum([inp.root.value * inp.weight for inp in neuron.inputs])
                weighted_sum += neuron.bias
                neuron.value = sigmoid(weighted_sum)
        return [n.value for n in self.layers[-1]]

    def learn(self, input_data, target_data):
        res = self.run(input_data)

        all_deltas = [None] * len(self.layers)
        output_deltas = []
        for i, neuron in enumerate(self.layers[len(self.layers) - 1]):
            error = target_data[i] - neuron.value
            delta = error * sigmoid_derivative(neuron.value)
            output_deltas.append(delta)
        all_deltas[len(self.layers) - 1] = output_deltas

        for layer_idx in range(len(self.layers) - 2, 0, -1):
            layer = self.layers[layer_idx]
            next_layer = self.layers[layer_idx + 1]
            next_deltas = all_deltas[layer_idx + 1]

            current_deltas = []
            for i, neuron in enumerate(layer):
                total_error = 0
                for j, next_neuron in enumerate(next_layer):
                    for axon in next_neuron.inputs:
                        if axon.root == neuron:
                            total_error += next_deltas[j] * axon.weight
                            break

                delta = sigmoid_derivative(neuron.value) * total_error
                current_deltas.append(delta)

            all_deltas[layer_idx] = current_deltas

        for layer_idx in range(1, len(self.layers)):
            layer = self.layers[layer_idx]
            deltas = all_deltas[layer_idx]

            for i, neuron in enumerate(layer):
                delta = deltas[i]
                for axon in neuron.inputs:
                    axon.weight += self.learning_rate * delta * axon.root.value

                neuron.bias += self.learning_rate * delta

        errors = [target_data[i] - res[i] for i in range(len(res))]
        return sum(e * e for e in errors) / len(errors)

    def __str__(self):
        res = ''
        for layer in self.layers:
            for neuron in layer:
                res += str(neuron.value) + ' '
            res += '\n'
        return res