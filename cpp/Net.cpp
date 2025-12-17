#include "../Net.h"
#include <chrono>

Net::Net(int inp_cnt, int hidden, int neurons_on_hidden) :
    gen(std::chrono::steady_clock::now().time_since_epoch().count()),
    dis(-1.0f, 1.0f),
    inputs_count(inp_cnt) {

    layers.emplace_back();
    for (int i = 0; i < inp_cnt; i++) {
        layers[0].emplace_back(std::make_shared<Neuron>());
    }

    for (int layer_idx = 1; layer_idx <= hidden; layer_idx++) {
        layers.emplace_back();
        for (int neuron_idx = 0; neuron_idx < neurons_on_hidden; neuron_idx++) {
            auto new_neuron = std::make_shared<Neuron>();
            for (const auto& prev_neuron : layers[layer_idx - 1]) {
                auto new_axon = std::make_shared<Axon>(prev_neuron, dis(gen));
                new_neuron->add_input(new_axon);
            }
            layers[layer_idx].emplace_back(new_neuron);
        }
    }

    layers.emplace_back();
    auto output_neuron = std::make_shared<Neuron>();
    for (const auto& prev_neuron : layers[hidden]) {
        auto new_axon = std::make_shared<Axon>(prev_neuron, dis(gen));
        output_neuron->add_input(new_axon);
    }
    layers.back().emplace_back(output_neuron);
}

double Net::run(const std::vector<int>& data) {
    for (int i = 0; i < data.size(); i++) {
        layers[0][i]->set_value(static_cast<double>(data[i]));
    }

    for (size_t layer_idx = 1; layer_idx < layers.size(); layer_idx++) {
        for (auto& neuron : layers[layer_idx]) {
            double sum = 0.0;
            for (auto& axon : neuron->get_inputs()) {
                sum += axon->get_root_value() * axon->get_weight();
            }
            neuron->set_value(sum);
            neuron->activate();
        }
    }

    return layers.back()[0]->get_value();
}

void Net::backpropagate(double target) {
    auto& output_layer = layers.back();
    double output_value = output_layer[0]->get_value();
    double output_error = output_value - target;
    double output_delta = output_error * Neuron::activate_function_derivative(output_value);

    std::vector<std::vector<double>> deltas(layers.size());
    deltas.back().push_back(output_delta);

    for (int layer_idx = static_cast<int>(layers.size()) - 2; layer_idx >= 0; --layer_idx) {
        for (int current_idx = 0; current_idx < layers[layer_idx].size(); ++current_idx) {
            double error = 0.0;
            for (int next_idx = 0; next_idx < layers[layer_idx + 1].size(); ++next_idx) {
                const auto& next_neuron = layers[layer_idx + 1][next_idx];
                for (const auto& axon : next_neuron->get_inputs()) {
                    if (axon->get_root().get() == layers[layer_idx][current_idx].get()) {
                        error += axon->get_weight() * deltas[layer_idx + 1][next_idx];
                        break;
                    }
                }
            }
            double delta = error * Neuron::activate_function_derivative(layers[layer_idx][current_idx]->get_value());
            deltas[layer_idx].push_back(delta);
        }
    }

    for (int layer_idx = static_cast<int>(layers.size()) - 1; layer_idx >= 1; --layer_idx) {
        for (int neuron_idx = 0; neuron_idx < layers[layer_idx].size(); ++neuron_idx) {
            double delta = deltas[layer_idx][neuron_idx];
            auto& neuron = layers[layer_idx][neuron_idx];

            for (auto& axon : neuron->get_inputs()) {
                for (int prev_idx = 0; prev_idx < layers[layer_idx - 1].size(); ++prev_idx) {
                    if (axon->get_root().get() == layers[layer_idx - 1][prev_idx].get()) {
                        double activation = layers[layer_idx - 1][prev_idx]->get_value();
                        double weight_change = learning_rate * delta * activation;
                        axon->set_weight(axon->get_weight() - weight_change);
                        break;
                    }
                }
            }
        }
    }
}

void Net::learn(const std::vector<std::pair<std::vector<int>, double>>& learn_data) {
    for (const auto& [input, target] : learn_data) {
        run(input);
        backpropagate(target);
    }
}