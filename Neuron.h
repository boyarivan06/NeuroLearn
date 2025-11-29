#ifndef NEURON_H
#define NEURON_H
#include <vector>

#include "Axon.h"


class Neuron {
    std::vector<std::shared_ptr<Axon>> inputs;
    //std::shared_ptr<Axon> output;
    double current_value = 0;

public:
    Neuron() = default;

    static double activate_function(double x);

    static double activate_function_derivative(double x);

    explicit Neuron(std::vector<std::shared_ptr<Axon>>);
    Neuron(std::initializer_list<std::shared_ptr<Axon>>);
    std::vector<std::shared_ptr<Axon>> get_inputs();
    void add_input(const std::shared_ptr<Axon>&);
    void remove_input(const std::shared_ptr<Axon> &);
    void set_value(double);
    [[nodiscard]] double get_value() const;
    [[nodiscard]] size_t inputs_count() const;
    double activate();
    std::shared_ptr<Axon> get_input(int index);
};


#endif //NEURON_H
