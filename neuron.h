#include "value.h"

typedef struct Neuron {
    int size;
    Value *bias;
    Value **weights;
} Neuron;

Neuron* create_neuron(int size);
Value* neuron_forward_pass(Neuron *neuron, Value **inputs);