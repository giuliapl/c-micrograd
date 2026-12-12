#include "neuron.h"

typedef struct Layer {
    int input_size;
    int output_size;
    Neuron **neurons;
} Layer;

Layer* create_layer(int input_size, int output_size);
Value** forward_pass(Value **inputs, Layer *layer);