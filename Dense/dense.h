#ifndef DENSE_H
#define DENSE_H
#include "../Matrix/matrix.h"

typedef struct{
	Matrix* weights;
	Matrix* biases;
	int num_layers;
} Dense;

typedef enum{
	DENSE_VALID, 
	DENSE_MALLOC_FAILED,
	DENSE_INVALID_LAYERS,
	DENSE_INVALID_INPUT_SIZE,
	DENSE_INVALID_OUTPUT_SIZE
} DenseError;

//Creates a dense model where layer sizes contains the number of nodes at each layer.
//Layer sizes must contain at least 3 parameters (input size, hidden layer size, and output size).
//Returns DENSE_INVALID_CREATE_SIZE when there are less than 3 layer sizes specified.
//Returns same flag when any of the layer sizes is 0 or negative.
//Returns DENSE_MALLOC_FAILED when allocating memory fails.
//Returns DENSE_VALID on success.
int create_dense_model(Dense* model, int* layer_sizes, int layer_sizes_size);

//Attempts to perform a prediction based on an input matrix.
//Input matrix should be organized such that columns represent features and rows represent entries.
//Output matrix should be the same height as input matrix, and same width as specified in layer creation.
//Returns DENSE_INVALID_INPUT_SIZE when input matrix is the wrong size.
//Returns DENSE_INVALID_OUTPUT_SIZE when output matrix is the wrong size.
//Returns DENSE_VALID on success.
int predict(Dense* model, Matrix* input, Matrix* output);

//Attempts to train the model based on input.
//Returns DENSE_INVALID_INPUT_SIZE when labels and inputs aren't compatible sizes.
//Returns DENSE_MALLOC_FAILED when allocating memory for internal computation matrices fails.
//Returns DENSE_VALID on success.
int train(Dense* model, Matrix* input, Matrix* true_values, int num_epochs, double learning_rate);

int compute_mse(Matrix* true_vals, Matrix* predicted_vals, double* mse);

//Frees a model created with create_dense_model.
void free_dense_model(Dense* model);

//Prints the weight matrices between layers.
//Primarily used for debugging purposes.
void print_weights(Dense* model, int precision);

//Prints the weight matrices between layers.
//Primarily used for debugging purposes.
void print_biases(Dense* model, int precision);

#endif
