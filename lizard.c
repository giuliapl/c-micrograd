#include "value.h"
#include <stdio.h>

int main(void) {
    // building the computational grah
    Value x = { .data = 2.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value y = { .data = 3.0, .prev_count = 0, .grad=0.0, .is_visited=0 };
    Value *n = apply(&x, &y, mul);
    printf("%f\t%f\t%f\t%zu\n", n->data, n->prev[0]->data, n->prev[1]->data, n->prev_count);
    Value *o = apply(n, NULL, my_tanh);
    // the graph is complete: o points to n through prev, and n links to x and y
    // now backward follows the prev pointers to build topo and update gradients in place
    backward(o);
    printf("%f\t%f\t%f\n", n->grad, x.grad, y.grad);
    
    return 0;
}
