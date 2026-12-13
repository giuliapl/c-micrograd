#ifndef C_MICROGRAD_VALUE_H
#define C_MICROGRAD_VALUE_H

#include <stddef.h>

typedef struct Value {
    double data; // the actual numerical value produced by this node (e.g. the result of an addition or multiplication)
    double grad; // the derivative of the final output (loss) with respect to this node's data
    struct Value **prev; // pointers to the previous nodes in the computational graph
    size_t prev_count; // number of previous nodes (parents)
    const char *op; // the operation that produced this value (e.g. '+', '*')
    void (*_backward)(struct Value *); // accumulates this node's gradient contributions in its predecessors
    int is_visited; // marks a node as visited (0 if not visited, 1 otherwise)
} Value;

Value* init_value(void);
Value* apply(Value *x, Value *y, void (*op) (Value *x, Value *y, Value *o));
void backward(Value *root);
void backward_add(Value *node);
void backward_mul(Value *node);
void backward_sub(Value *node);
void backward_square(Value *node);
void backward_tanh(Value *node);
void add(Value *x, Value *y, Value *o);
void mul(Value *x, Value *y, Value *o);
void sub(Value *x, Value *y, Value *o);
void square(Value *x, Value *y, Value *o);
void my_tanh(Value *x, Value *y, Value *o);

#endif
