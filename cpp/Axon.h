#ifndef AXON_H
#define AXON_H
#pragma once
#include <memory>

class Neuron;


class Axon {
    std::shared_ptr<Neuron> root;
    double weight = 0.1;

public:
    Axon(const std::shared_ptr<Neuron>&, double);
    [[nodiscard]] double get_weight() const;
    void set_weight(double w);


    [[nodiscard]] double get_root_value() const;

    std::shared_ptr<Neuron> get_root();
};


#endif //AXON_H
