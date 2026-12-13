#ifndef C_MICROGRAD_LAYER_H
#define C_MICROGRAD_LAYER_H

#include "neuron.h"

typedef struct Layer {
    int input_size;
    int output_size;
    Neuron **neurons;
} Layer;

Layer* create_layer(int input_size, int output_size);
Value** layer_forward_pass(Value **inputs, Layer *layer);

#endif
