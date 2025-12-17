//
// Created by Иван Бояринцев on 26.11.25.
//

#include "Axon.h"

#include "../Neuron.h"

Axon::Axon(const std::shared_ptr<Neuron> &_root, double _weight) {
    root = _root;
    weight = _weight;
}

double Axon::get_weight() const {
    return weight;
}

void Axon::set_weight(const double w) {
    weight = w;
}

double Axon::get_root_value() const {
    return root->get_value();
}

std::shared_ptr<Neuron> Axon::get_root() {
    return root;
}
