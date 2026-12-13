#ifndef C_MICROGRAD_NEURON_H
#define C_MICROGRAD_NEURON_H

#include "value.h"

typedef struct Neuron {
    int size;
    Value *bias;
    Value **weights;
} Neuron;

Neuron* create_neuron(int size);
Value* neuron_forward_pass(Neuron *neuron, Value **inputs);

#endif
