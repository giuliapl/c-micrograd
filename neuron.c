#include "neuron.h"
#include <stdio.h>
#include <stdlib.h>

Neuron* create_neuron(int size) {
    Value *bias = init_value();
    if (bias == NULL) {
        fprintf(stderr, "create_neuron: Memory allocation failed\n");
        return NULL;
    }

    Value **weights = calloc(size, sizeof(Value*));
    if (weights == NULL) {
        fprintf(stderr, "create_neuron: Memory allocation failed\n");
        return NULL;
    }

    for (int i = 0; i < size; i++) {
        weights[i] = init_value();
    }
    
    Neuron *neuron = malloc(sizeof(Neuron));
    if (neuron == NULL) {
        fprintf(stderr, "create_neuron: Memory allocation failed\n");
        return NULL;
    }

    neuron->size = size;
    neuron->bias = bias;
    neuron->weights = weights;

    return neuron;   
}

Value* neuron_forward_pass(Neuron *neuron, Value **inputs) {
    Value *z_tot = init_value();
    z_tot->data = 0.0;

    for (int i = 0; i < neuron->size; i++) {
        Value *z = apply(inputs[i], neuron->weights[i], mul);
        z_tot = apply(z, z_tot, add);
    }

    Value *n = apply(z_tot, neuron->bias, add);
    Value *output = apply(n, NULL, my_tanh);

    return output;
}