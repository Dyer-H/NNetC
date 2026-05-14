# NNetC
This project was created as a way to prototype neural networks using your CPU with faster training and inference times than tensorflow. The project still in early stages of development, but there is currently a way to train a fully connected neural network using ReLU for regression problems.

## Usage
Currently, there is no makefile, so I have been compiling by doing 
``` gcc -O3 test_dense.c dense.c ../Matrix/matrix.c ```
to compile my test_dense.c file in the Dense folder. Ideally, with more work, I will get rid of relational dependencies, and create a makefile so that compilation becomes a bit easier.

## Performance
In the two benchmarks I have tested the code on, I have seen between 50-200x improvement in training time compared to tensorflow. The benchmarks were performed on Arch Linux on an x86-64 system.
