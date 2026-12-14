# c-micrograd

Scalar autograd and a tiny neural network in C, inspired by [Karpathy’s micrograd lecture](https://github.com/karpathy/nn-zero-to-hero/tree/master/lectures/micrograd).

Run the training demo with `make && ./lizard`.

**Gradient check.** For `z = (x - y)²` with `x = 2` and `y = 3`, both this C implementation and [Karpathy’s Python micrograd](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) give `z = 1`, `x.grad = -2`, and `y.grad = 2` after `backward()`.

**Training check.** With identical starting parameters, a 2 → 2 → 1 tanh MLP gave losses of `1.823830` and `1.226595` before its first two updates. C and Python predictions, losses, gradients, and updated parameters matched within `1e-12`.

**Speed check.** Just for fun. Building and backpropagating `z = x * y + x` 100,000 times took 4.59 ms in C (GCC `-O2`) and 490.8 ms in CPython 3.15.2, about 107× faster in C on an Intel i5-1135G7 (median of five runs).
