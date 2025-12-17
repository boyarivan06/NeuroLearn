cmake_minimum_required(VERSION 3.31)
project(Neuro)

set(CMAKE_CXX_STANDARD 20)

add_library(NeuroLib STATIC
        Axon.cpp
        Neuron.cpp
        Net.cpp
        Axon.h
        Neuron.h
        Net.h
)

add_executable(Neuro main.cpp)
target_link_libraries(Neuro NeuroLib)