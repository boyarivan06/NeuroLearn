#pragma once
#include <vector>
#include <memory>
#include <random>
#include "../Neuron.h"

class Net {
private:
    std::mt19937 gen;
    std::uniform_real_distribution<float> dis;
    std::vector<std::vector<std::shared_ptr<Neuron>>> layers;
    int inputs_count;
    double learning_rate = 2.0;

public:
    Net(int inp_cnt, int hidden, int neurons_on_hidden);
    double run(const std::vector<int>& data);
    void learn(const std::vector<std::pair<std::vector<int>, double>>& learn_data);

private:
    void backpropagate(double target);
};