#ifndef C_MICROGRAD_MLP_H
#define C_MICROGRAD_MLP_H

#include "layer.h"

typedef struct MLP {
    int input_size;
    Layer **layers;
    int nlayers;
} MLP;

MLP* create_mlp(int input_size, int layers[], int layers_len);
Value** forward_pass(Value **inputs, MLP *mlp);
void update(double learning_rate, MLP *mlp);
void zerograd(MLP *mlp);

#endif
