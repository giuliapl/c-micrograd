#include "value.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    Value **nodes;
    size_t len;
    size_t capacity;
} Topo;

Value* init_value(void) {
    Value *value = malloc(sizeof(Value));
    if (value == NULL) {
        fprintf(stderr, "init_value: Memory allocation failed\n");
        return NULL;
    }
    value->grad = 0;
    value->is_visited = 0;
    value->data = (double)rand() / RAND_MAX;
    value->op = "";
    value->_backward = NULL;
    value->prev_count = 0;
    value->prev = NULL;

    return value;
}

void add(Value *x, Value *y, Value *o) {
    o->data = x->data + y->data;
    o->op = "+";
    o->_backward = backward_add;
}

void mul(Value *x, Value *y, Value *o) {
    o->data = x->data * y->data;
    o->op = "*";
    o->_backward = backward_mul;
}

void sub(Value *x, Value *y, Value *o) {
    o->data = x->data - y->data;
    o->op = "-";
    o->_backward = backward_sub;
}

void square(Value *x, Value *y, Value *o) {
    (void)y;
    o->data = x->data * x->data;
    o->op = "**";
    o->_backward = backward_square;
}

void backward_add(Value *node) {
    node->prev[0]->grad += 1.0 * node->grad;
    node->prev[1]->grad += 1.0 * node->grad;
}

void backward_mul(Value *node) {
    node->prev[0]->grad += node->prev[1]->data * node->grad;
    node->prev[1]->grad += node->prev[0]->data * node->grad;
}

void backward_sub(Value *node) {
    node->prev[0]->grad += 1.0 * node->grad;
    node->prev[1]->grad -= 1.0 * node->grad;
}

void backward_square(Value *node) {
    node->prev[0]->grad += 2 * node->prev[0]->data * node->grad;
}

void backward_tanh(Value *node) {
    node->prev[0]->grad += (1 - (node->data * node->data)) * node->grad;
}

/* Activation function. Squashes between -1 and +1. Could have used library tanh too as well. */
void my_tanh(Value *x, Value *y, Value *o) {
    (void)y;
    double t = (exp(2*x->data) - 1) / (exp(2*x->data) + 1);
    o->data = t;
    o->op = "tanh";
    o->_backward = backward_tanh;
}

static int build_topo(Value *node, Topo *topo) {
    // Shared predecessors should appear only once in the output
    if (node->is_visited) return 1; // 1 means success, so the caller can keep going

    // Mark on entry, then visit the operands this node depends on
    node->is_visited = 1;
    for (size_t i = 0; i < node->prev_count; i++) {
        if (!build_topo(node->prev[i], topo)) return 0;
    }
    // Appending requires a free slot in the output array
    if (topo->len == topo->capacity) {
        size_t new_capacity = topo->capacity + 8;
        Value **tmp_topo = realloc(topo->nodes, new_capacity * sizeof *topo->nodes);
        if (tmp_topo == NULL) {
            fprintf(stderr, "build_topo: Memory allocation failed\n");
            return 0;
        }
        topo->nodes = tmp_topo;
        topo->capacity = new_capacity;
    }

    // Append after the operands so reverse order works for backpropagation
    topo->nodes[topo->len] = node;
    topo->len += 1;
    return 1;
}

/* Propagates gradients from the output node back through the computational graph */
void backward(Value *root) {
    // build topological sorted nodes list
    Topo topo = {.capacity = 8};
    topo.nodes = calloc(topo.capacity, sizeof *topo.nodes);
    if (topo.nodes == NULL) {
        fprintf(stderr, "backward: Memory allocation failed\n");
        return;
    }
    if (!build_topo(root, &topo)) {
        // if we are here it means topo failed to allocate mem for nodes
        free(topo.nodes);
        return;
    }
    // root.grad has no influence on itself
    root->grad = 1.0;
    // iterate over the nodes in reverse topological order
    for (size_t i = topo.len; i > 0; i--) {
        Value *node = topo.nodes[i - 1];
        if (node->_backward == NULL) continue;
        node->_backward(node);
    }
    free(topo.nodes);
}

/* Create a result node, link its operands, and run the forward operation. */
Value *apply(Value *x, Value *y, void (*op) (Value *x, Value *y, Value *o)) {
    if (x == NULL) {
        return NULL;
    }

    Value *result = malloc(sizeof(Value)); // allocate a graph node to hold the result

    if (result == NULL) {
        fprintf(stderr, "apply: Memory allocation failed\n");
        return NULL;
    }
    int operands = 2;
    if (y == NULL) {
        operands = 1;
    }
    // If y is null, it means that the op we are going to perform is a unary operation (e.g. tanh).
    result->prev = malloc(operands * sizeof *result->prev);
    if (result->prev == NULL) {
        free(result);
        fprintf(stderr, "apply: Memory allocation failed\n");
        return NULL;
    }
    result->prev[0] = x; // link the left operand in the graph
    if (operands > 1){
        result->prev[1] = y; // link the right operand in the graph
    }
    result->prev_count = operands; // record how many predecessor entries to traverse.
    op(x, y, result); // perform mathematical operation
    result->grad = 0.0;
    result->is_visited = 0;

    return result;
}
