#include "layer.h"
#include "neuron.h"
#include "value.h"
#include <stdio.h>
#include <stdlib.h>

Layer* create_layer(int input_size, int output_size) {
    Layer *layer = malloc(sizeof(Layer));
    if (layer == NULL) {
        fprintf(stderr, "create_layer: Memory allocation failed\n");
        return NULL;
    }
    
    Neuron **neurons = calloc(output_size, sizeof(Neuron*));
    if (neurons == NULL) {
        fprintf(stderr, "create_layer: Memory allocation failed\n");
        return NULL;
    }

    for (int i = 0; i < output_size; i++) {
        Neuron *neuron = create_neuron(input_size);
        neurons[i] = neuron;
    }
    
    layer->input_size = input_size;
    layer->output_size = output_size;
    layer->neurons = neurons;

    return layer;
}

Value** layer_forward_pass(Value **inputs, Layer *layer) {
    Value **values = calloc(layer->output_size, sizeof(Value *));
    if (values == NULL) {
        fprintf(stderr, "forward_pass (layer): Memory allocation failed\n");
        return NULL;
    }
    
    for (int i = 0; i < layer->output_size; i++) {
        Value *value = neuron_forward_pass(layer->neurons[i], inputs);
        values[i] = value;
    }

    return values;
}