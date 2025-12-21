from neuro_lib.net import Net
from PIL import Image
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import io
import warnings

warnings.filterwarnings('ignore')

net = Net(8, 2, 10, 1, 0.05)
data = []
targets = []

for i in range(2 ** 8):
    s = bin(i)[2:].zfill(8)
    data.append([int(char) for char in s])
    while "11" in s:
        s = s.replace("11", "1")
    targets.append([int(s.count("1") == 2)])

gif_frames = []

for epoch in range(1600000):
    net.learn(data[epoch % len(data)], targets[epoch % len(targets)])

    if epoch % 10000 == 0:
        print(f"Эпоха {epoch}")

        G = nx.DiGraph()
        layer_weights = {}
        layer_edges = {}

        for i in range(net.inputs_count):
            G.add_node(f"I{i}", layer=0)

        for layer_idx in range(net.hidden_layers_count):
            for neuron_idx in range(net.neurons_per_layer):
                G.add_node(f"H{layer_idx}_{neuron_idx}", layer=layer_idx + 1)

        for i in range(net.outputs_count):
            G.add_node(f"O{i}", layer=net.hidden_layers_count + 1)

        layer_weights[0] = []
        layer_edges[0] = []
        for i in range(net.inputs_count):
            for j in range(net.neurons_per_layer):
                weight = net.layers[1][j].inputs[i].weight
                layer_weights[0].append(abs(weight))
                if abs(weight) > 0.05:
                    G.add_edge(f"I{i}", f"H0_{j}", weight=weight, layer=0)
                    layer_edges[0].append((f"I{i}", f"H0_{j}", weight))

        if net.hidden_layers_count > 1:
            for layer_idx in range(2, net.hidden_layers_count + 1):
                layer_weights[layer_idx - 1] = []
                layer_edges[layer_idx - 1] = []
                for i in range(net.neurons_per_layer):
                    for j in range(net.neurons_per_layer):
                        weight = net.layers[layer_idx][j].inputs[i].weight
                        layer_weights[layer_idx - 1].append(abs(weight))
                        if abs(weight) > 0.05:
                            G.add_edge(f"H{layer_idx - 2}_{i}", f"H{layer_idx - 1}_{j}", weight=weight,
                                       layer=layer_idx - 1)
                            layer_edges[layer_idx - 1].append(
                                (f"H{layer_idx - 2}_{i}", f"H{layer_idx - 1}_{j}", weight))

        last_layer_idx = net.hidden_layers_count
        layer_weights[last_layer_idx] = []
        layer_edges[last_layer_idx] = []
        for i in range(net.neurons_per_layer):
            weight = net.layers[net.hidden_layers_count + 1][0].inputs[i].weight
            layer_weights[last_layer_idx].append(abs(weight))
            if abs(weight) > 0.05:
                G.add_edge(f"H{net.hidden_layers_count - 1}_{i}", "O0", weight=weight, layer=last_layer_idx)
                layer_edges[last_layer_idx].append((f"H{net.hidden_layers_count - 1}_{i}", "O0", weight))

        edges_to_remove = []
        for layer_idx, weights in layer_weights.items():
            if weights:
                avg_weight = np.mean(weights)
                if layer_idx in layer_edges:
                    for u, v, weight in layer_edges[layer_idx]:
                        if abs(weight) <= avg_weight:
                            edges_to_remove.append((u, v))

        G.remove_edges_from(edges_to_remove)
        # nodes_to_remove = [node for node in G.nodes() if G.degree(node) == 0]
        # G.remove_nodes_from(nodes_to_remove)

        plt.figure(figsize=(12, 8))

        if len(G.nodes()) > 0:
            pos = {}
            for i in range(net.hidden_layers_count + 2):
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
            elif layer == net.hidden_layers_count + 1:
                node_colors.append('#45B7D1')
            else:
                node_colors.append('#4ECDC4')

        if len(G.nodes()) > 0:
            degrees = dict(G.degree())
            max_degree = max(degrees.values()) if degrees else 1
            node_sizes = [150 + 250 * (degrees[node] / max_degree) for node in G.nodes()]

            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                                   alpha=0.8, edgecolors='black', linewidths=1.5)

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

                nx.draw_networkx_edges(G, pos, edgelist=edges, width=edge_widths,
                                       edge_color=edge_colors, alpha=0.6, arrowsize=10,
                                       arrowstyle='->', connectionstyle='arc3,rad=0.1')

        plt.title(f'Эпоха: {epoch:,}', fontsize=14)
        plt.text(0.5, -0.12, f'Узлов: {len(G.nodes())} | Связей: {len(G.edges())}',
                 transform=plt.gca().transAxes, ha='center', fontsize=10)
        plt.axis('off')
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=70, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        gif_frames.append(img.copy())
        plt.close()

        print(f"  Узлов: {len(G.nodes())}, Связей: {len(G.edges())}")

if len(gif_frames) > 0:
    print(f"\nСохранение GIF с {len(gif_frames)} кадрами...")
    for i in range(len(gif_frames)):
        gif_frames[i] = gif_frames[i].resize((800, 500), Image.Resampling.LANCZOS)

    gif_frames[0].save(
        'neural_network_evolution.gif',
        format='GIF',
        save_all=True,
        append_images=gif_frames[1:],
        duration=60,
        loop=0,
        optimize=True
    )
    print("GIF сохранен")

errors = []
er1 = 0
ers = 0
target_ones = sum(t[0] for t in targets)

for i in range(len(data)):
    output = net.run(data[i])[0]
    target = targets[i][0]
    error = abs(output - target)
    errors.append(error)
    if error > 0.5:
        ers += 1
        if target == 1:
            er1 += 1

print(f"\nМаксимальная ошибка: {max(errors):.4f}")
print(f"Средняя ошибка: {sum(errors) / len(errors):.4f}")
print(f"Значительных ошибок на единицах: {er1} ({100 * er1 / target_ones if target_ones > 0 else 0:.1f}%)")
print(f"Всего значительных ошибок: {ers} ({100 * ers / len(targets):.1f}%)")