#include "value.h"
#include "layer.h"
#include <stdio.h>

int main(void) {
    // building the computational grah
    Value first_input = { .data = 2.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value second_input = { .data = 4.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value *inputs[2];
    inputs[0] = &first_input; 
    inputs[1] = &second_input; 
    Layer *layer = create_layer(2, 4);
    Value **values = layer_forward_pass(inputs, layer);

    // the graph is complete: o points to n through prev, and n links to x and y
    // now backward follows the prev pointers to build topo and update gradients in place
    // backward(final one value of values);
    // printf("%f\t%f\n", w.grad, bias.grad);

    return 0;
}
