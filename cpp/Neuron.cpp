#include "../Neuron.h"



double Neuron::activate_function(double x) {
    return 1/(1+exp(-x));
}

double Neuron::activate_function_derivative(double x) {
    return x*(1-x);
}

Neuron::Neuron(std::vector<std::shared_ptr<Axon>> _inputs) {
    inputs = std::move(_inputs);
}

Neuron::Neuron(const std::initializer_list<std::shared_ptr<Axon>> args) {
     for (const auto& arg: args) {
         inputs.emplace_back(arg);
     }
}

std::vector<std::shared_ptr<Axon>> Neuron::get_inputs() {
    return inputs;
}

void Neuron::add_input(const std::shared_ptr<Axon>& input) {
    inputs.emplace_back(input);
}

void Neuron::remove_input(const std::shared_ptr<Axon> &input) {
    for (int i = 0; i < inputs.size(); i++) {
        if (inputs[i] == input) {
            inputs.erase(inputs.begin()+i);
            break;
        }
        if (i == inputs.size()-1) throw std::invalid_argument("there is no such neuron");
    }
}

void Neuron::set_value(double v) {
    current_value = v;
}

double Neuron::get_value() const {
    return current_value;
}

size_t Neuron::inputs_count() const {
    return inputs.size();
}


double Neuron::activate() {
    current_value = activate_function(current_value); /// sigmoid
    return current_value;
}

std::shared_ptr<Axon> Neuron::get_input(const int index) {
    return inputs[index];
}
