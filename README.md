# Micrograd (from scratch)

This project is my implementation of **Micrograd**, a tiny automatic differentiation engine inspired by Andrej Karpathy’s work.

I built this by following the concepts explained in his video and implementing everything from scratch to deeply understand how backpropagation and neural networks work under the hood.

##  Features

* Scalar-based automatic differentiation engine
* Dynamic computational graph construction
* Backpropagation implementation
* Supports basic operations:

  * Addition
  * Multiplication
  * Power
  * Tanh 
* Simple neural network components

##  What I Learned

* How computational graphs are built dynamically
* How gradients flow using the chain rule
* Internals of backpropagation
* How neural networks can be built from scratch without frameworks




##  Installation

Clone the repository:
git clone https://github.com/rajes007-hub/autograd-from-scratch.git



##  Usage

Example of creating a simple computational graph:

```python
from micrograd.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b
d = c + a

d.backward()

print(d.data)   # forward value
print(a.grad)   # gradient of a
print(b.grad)   # gradient of b
```

##  Example: Simple Neural Network (if implemented)

```python
from micrograd.nn import MLP

model = MLP(3, [4, 4, 1])

x = [1.0, 2.0, 3.0]
y_pred = model(x)

print(y_pred)
```

##  Inspiration

This project is inspired by:

* Andrej Karpathy’s Micrograd project
* His educational video on building backprop from scratch

##  Acknowledgements

Big thanks to Andrej Karpathy for making such clear and insightful explanations.

⭐ If you found this useful, consider giving the repo a star!
