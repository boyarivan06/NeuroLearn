#include <iostream>
#include "../Net.h"

int main() {
    auto net = Net(2, 2, 4);

    std::vector<std::pair<std::vector<int>, double>> xor_data = {
        {{0,0}, 0},
        {{0,1}, 1},
        {{1,0}, 1},
        {{1,1}, 0}
    };

    std::cout << "Before learning:" << std::endl;
    for (const auto& test : xor_data) {
        double result = net.run(test.first);
        std::cout << test.first[0] << "," << test.first[1] << " -> " << result << std::endl;
    }

    for (int epoch = 0; epoch < 30001; epoch++) {
        net.learn(xor_data);

        if (epoch % 5000 == 0) {
            double total_error = 0;
            for (const auto& test : xor_data) {
                double output = net.run(test.first);
                double error = output - test.second;
                total_error += error * error;
            }
            std::cout << "Epoch " << epoch << ", MSE: " << total_error / xor_data.size() << std::endl;
        }
    }

    std::cout << "\nAfter learning:" << std::endl;
    for (const auto& test : xor_data) {
        double result = net.run(test.first);
        std::cout << test.first[0] << "," << test.first[1] << " -> " << result
                  << " (expected: " << test.second << ")" << std::endl;
    }

    return 0;
}