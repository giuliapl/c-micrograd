#include "mlp.h"
#include "layer.h"
#include "value.h"
#include <stdio.h>
#include <stdlib.h>

MLP* create_mlp(int input_size, int layers[], int layers_len) {
    MLP *mlp = malloc(sizeof(MLP));
    if (mlp == NULL) {
        fprintf(stderr, "create_mlp: Memory allocation failed\n");
        return NULL;
    }
    mlp->layers = calloc(layers_len, sizeof(Layer*));
    if (mlp->layers == NULL) {
        fprintf(stderr, "create_mlp: Memory allocation failed\n");
        return NULL;
    }
    int size_prev_layer = input_size;

    for (int i = 0; i < layers_len; i++) {
        Layer *layer = create_layer(size_prev_layer, layers[i]);
        size_prev_layer = layers[i];
        mlp->layers[i] = layer;
    }

    mlp->input_size = input_size;
    mlp->nlayers = layers_len;

    return mlp;
}

Value** forward_pass(Value **inputs, MLP *mlp) {
    Value **values = inputs;
    for (int i = 0; i < mlp->nlayers; i++) {
        values = layer_forward_pass(values, mlp->layers[i]);
    }

    return values;
}