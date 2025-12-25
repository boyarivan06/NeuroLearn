import json

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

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

    def dump_json(self) -> str:
        res = []
        for layer in self.layers[1:]:
            matrix = []
            for neuron in layer:
                matrix.append([i.weight for i in neuron.inputs])
            res.append(matrix)
        ret = json.dumps(res, indent=4)
        return ret


    def load_json(self, json_str):
        data = json.loads(json_str)
        self.inputs_count = len(data[0][0])
        self.hidden_layers_count = len(data)-1
        self.neurons_per_layer = len(data[0])
        self.outputs_count = len(data[-1][0])
        self.layers = [[Neuron() for _ in range(self.inputs_count)]] + [[Neuron() for _ in range(self.neurons_per_layer)] for _ in range(self.hidden_layers_count)] + [[Neuron() for _ in range(self.outputs_count)]]
        for layer_id, matrix in enumerate(data):
            for neuron_id, neuron_inputs in enumerate(matrix):
                for input_id, weight in enumerate(neuron_inputs):
                    self.layers[layer_id+1][neuron_id].add_input(Axon(self.layers[layer_id][input_id], weight))

    def make_graph(net, ax=None, filter_edges: bool = True):
        G = nx.DiGraph()
        layer_weights = {}
        layer_edges = {}

        # Настройка фигуры и оси: корректно используем переданный ax, не пересоздаём фигуру лишний раз
        if ax is None:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111)
            create_new_figure = True
        else:
            fig = ax.figure
            create_new_figure = False
        ax.clear()

        # Узлы входного слоя
        for i in range(net.inputs_count):
            G.add_node(f"I{i}", layer=0)

        # Узлы скрытых слоёв (если есть)
        for layer_idx in range(net.hidden_layers_count):
            for neuron_idx in range(net.neurons_per_layer):
                G.add_node(f"H{layer_idx}_{neuron_idx}", layer=layer_idx + 1)

        # Узлы выходного слоя
        output_layer_index = net.hidden_layers_count + 1 if net.hidden_layers_count > 0 else 1
        for i in range(net.outputs_count):
            G.add_node(f"O{i}", layer=output_layer_index)

        # Связи между слоями
        # 1) Входы -> скрытый слой (если скрытые слои есть)
        if net.hidden_layers_count > 0:
            layer_weights[0] = []
            layer_edges[0] = []
            for i in range(net.inputs_count):
                for j in range(net.neurons_per_layer):
                    weight = net.layers[1][j].inputs[i].weight
                    layer_weights[0].append(abs(weight))
                    if abs(weight) > 0.05:
                        G.add_edge(f"I{i}", f"H0_{j}", weight=weight, layer=0)
                        layer_edges[0].append((f"I{i}", f"H0_{j}", weight))

            # 2) Между скрытыми слоями (если их больше одного)
            if net.hidden_layers_count > 1:
                for layer_idx in range(2, net.hidden_layers_count + 1):
                    layer_weights[layer_idx - 1] = []
                    layer_edges[layer_idx - 1] = []
                    for i in range(net.neurons_per_layer):
                        for j in range(net.neurons_per_layer):
                            weight = net.layers[layer_idx][j].inputs[i].weight
                            layer_weights[layer_idx - 1].append(abs(weight))
                            if abs(weight) > 0.05:
                                G.add_edge(
                                    f"H{layer_idx - 2}_{i}",
                                    f"H{layer_idx - 1}_{j}",
                                    weight=weight,
                                    layer=layer_idx - 1,
                                )
                                layer_edges[layer_idx - 1].append(
                                    (f"H{layer_idx - 2}_{i}", f"H{layer_idx - 1}_{j}", weight)
                                )

            # 3) Последний скрытый слой -> выходы
            last_layer_idx = net.hidden_layers_count
            layer_weights[last_layer_idx] = []
            layer_edges[last_layer_idx] = []
            for i in range(net.neurons_per_layer):
                for j in range(net.outputs_count):
                    weight = net.layers[net.hidden_layers_count + 1][j].inputs[i].weight
                    layer_weights[last_layer_idx].append(abs(weight))
                    if abs(weight) > 0.05:
                        G.add_edge(
                            f"H{net.hidden_layers_count - 1}_{i}",
                            f"O{j}",
                            weight=weight,
                            layer=last_layer_idx,
                        )
                        layer_edges[last_layer_idx].append(
                            (f"H{net.hidden_layers_count - 1}_{i}", f"O{j}", weight)
                        )
        else:
            # Случай без скрытых слоёв: входы напрямую соединены с выходами
            layer_weights[0] = []
            layer_edges[0] = []
            # В этом случае в Net слои: [inputs] + [outputs]
            for i in range(net.inputs_count):
                for j in range(net.outputs_count):
                    weight = net.layers[1][j].inputs[i].weight
                    layer_weights[0].append(abs(weight))
                    if abs(weight) > 0.05:
                        G.add_edge(f"I{i}", f"O{j}", weight=weight, layer=0)
                        layer_edges[0].append((f"I{i}", f"O{j}", weight))

        # Удаляем наиболее слабые связи на основе среднего веса, но не очищаем слой полностью
        edges_to_remove = []
        if filter_edges:
            for layer_idx, weights in layer_weights.items():
                if weights:
                    avg_weight = np.mean(weights)
                    if layer_idx in layer_edges:
                        layer_edges_list = layer_edges[layer_idx]
                        # Не удаляем единственное ребро в слое по среднему порогу
                        if len(layer_edges_list) <= 1:
                            continue
                        for u, v, weight in layer_edges_list:
                            # Удаляем только связи явно слабее среднего
                            if abs(weight) < avg_weight:
                                edges_to_remove.append((u, v))

        G.remove_edges_from(edges_to_remove)

        # Раскладываем узлы по слоям
        if len(G.nodes()) > 0:
            pos = {}
            max_layer_index = output_layer_index
            for i in range(max_layer_index + 1):
                layer_nodes = [n for n in G.nodes() if G.nodes[n]['layer'] == i]
                if layer_nodes:
                    y_positions = np.linspace(-1, 1, len(layer_nodes))
                    for node, y in zip(sorted(layer_nodes), y_positions):
                        pos[node] = (i, y)

        node_colors = []
        for node in G.nodes():
            layer = G.nodes[node]['layer']
            if layer == 0:
                node_colors.append('#FF6B6B')
            elif layer == output_layer_index:
                node_colors.append('#45B7D1')
            else:
                node_colors.append('#4ECDC4')

        if len(G.nodes()) > 0:
            degrees = dict(G.degree())
            max_degree = max(degrees.values()) if degrees else 0
            if max_degree == 0:
                node_sizes = [50 for _ in G.nodes()]
            else:
                node_sizes = [50 + 100 * (degrees[node] / max_degree) for node in G.nodes()]

            nx.draw_networkx_nodes(
                G,
                pos,
                node_color=node_colors,
                node_size=node_sizes,
                alpha=0.8,
                edgecolors='black',
                linewidths=1.0,
                ax=ax,
            )

            if len(G.edges()) > 0:
                edges = list(G.edges())
                edge_weights = [abs(G[u][v]['weight']) for u, v in edges]
                max_weight = max(edge_weights) if edge_weights else 1
                edge_widths = [1 + 5 * (w / max_weight) for w in edge_weights]

                edge_colors = []
                for u, v in edges:
                    weight = G[u][v]['weight']
                    if weight > 0:
                        edge_colors.append((0.2, 0.8, 0.2, 0.6))
                    else:
                        edge_colors.append((0.8, 0.2, 0.2, 0.6))

                nx.draw_networkx_edges(
                    G,
                    pos,
                    edgelist=edges,
                    width=edge_widths,
                    edge_color=edge_colors,
                    alpha=0.6,
                    arrowsize=10,
                    arrowstyle='->',
                    connectionstyle='arc3,rad=0.1',
                    ax=ax,
                )
        ax.axis('off')
        fig.tight_layout()
        return fig if create_new_figure else ax.figure

