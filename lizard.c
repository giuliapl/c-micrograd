#include "value.h"
#include "mlp.h"
#include <stdio.h>

int main(void) {
    // x1
    Value a1 = { .data = 2.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value b1 = { .data = 0.5, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value c1 = { .data = 1.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value *x1[3];
    x1[0] = &a1; 
    x1[1] = &b1;
    x1[2] = &c1;

    // x2
    Value a2 = { .data = 0.1, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value b2 = { .data = -0.5, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value c2 = { .data = -1.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value *x2[3];
    x2[0] = &a2; 
    x2[1] = &b2;
    x2[2] = &c2;

    Value **inputs[2] = { x1, x2 };

    // predictions
    Value y_expected1 = { .data = -1.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value y_expected2 = { .data = 1.0, .prev_count = 0, .grad = 0.0, .is_visited=0 };
    Value *y_expected[2];
    y_expected[0] = &y_expected1;
    y_expected[1] = &y_expected2;

    // mlp
    int layers[3] = { 5, 4, 1 }; 
    MLP *mlp = create_mlp(3, layers, 3);
    
    for (int j = 0; j < 100; j++) {
        printf("epoch %d\n", j); 
        // forward
        Value **predictions[2] = { 0 };
        for (int i = 0; i < 2; i++) {
            Value **y_predictions = forward_pass(inputs[i], mlp);
            printf("current: %f - expected: %f\n", y_predictions[0]->data, y_expected[i]->data);
            predictions[i] = y_predictions;
        }
    
        // loss
        Value *loss = init_value();
        loss->data = 0.0;
        for (int i = 0; i < 2; i++) {
            Value *delta = apply(y_expected[i], predictions[i][0], sub);
            Value *sq = apply(delta, NULL, square);
            loss = apply(loss, sq, add);
        }
        zerograd(mlp);
        backward(loss);
        update(0.1, mlp);
    }

    return 0;
}
