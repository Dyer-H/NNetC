#include "dense.h"
#include "../Matrix/matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static double box_muller(double mean, double stddev){
	double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    
    return mean + stddev * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void shuffle(int *arr, int n){
    for (int i = n - 1; i > 0; i--){
        int j = rand() % (i + 1); 
        int temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
    }
}

static void activate_relu(Matrix* matrix){
	for (int i=0; i<matrix->height * matrix->width; i++){
		if (matrix->data[i] < 0.0){
			matrix->data[i] = 0.0;
		}
	}
}

static void add_bias(Matrix* input, Matrix* bias){
	for (int i=0; i<input->height; i++){
		for (int j=0; j<input->width; j++){
			input->data[i*input->width+j] += bias->data[j];
		}
	}
}

static void create_he_matrix(Matrix* matrix, int height, int width, double* data){
	matrix->width = width;
	matrix->height = height;
	matrix->data = data;
	for (int i=0; i<matrix->width * matrix->height; i++){
		matrix->data[i] = box_muller(0.0, sqrt(2.0/height));
	}
}

int create_dense_model(Dense* model, int* layer_sizes, int layer_sizes_size){
	if (layer_sizes_size < 3){
		return DENSE_INVALID_LAYERS;
	}
	for (int i=0; i<layer_sizes_size; i++){
		if (layer_sizes[i] <= 0){
			return DENSE_INVALID_LAYERS;
		}
	}
	model->num_layers = layer_sizes_size;
	model->biases = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-1));
	model->weights = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-1));
	if (model->biases == NULL || model->weights == NULL){
		return DENSE_MALLOC_FAILED;
	}
	for (int i=0; i<model->num_layers-1; i++){
		int height = layer_sizes[i];
		int width = layer_sizes[i+1];
		double* data = (double*)malloc(sizeof(double)*(height*width));
		if (data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		create_he_matrix(&model->weights[i], height, width, data);
		data = (double*)malloc(sizeof(double)*width);
		if (data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		for (int i=0; i<width; i++){
			data[i] = 0.0;
		}
		create_matrix(&model->biases[i], 1, width, data, width);
		data = NULL;
	}
	return DENSE_VALID;
}


int predict(Dense* model, Matrix* input, Matrix* output){
	if (model->weights[0].height != input->width){
		return DENSE_INVALID_INPUT_SIZE;
	}
	if (output->height != input->height || output->width != model->weights[model->num_layers-2].width){
		return DENSE_INVALID_INPUT_SIZE;
	}
	Matrix* sub_matrices = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-2));
	if (sub_matrices == NULL){
		return DENSE_MALLOC_FAILED;
	}
	for (int i=0; i<model->num_layers-2; i++){
		sub_matrices[i].height = input->height;
		sub_matrices[i].width = model->weights[i].width;
		int length = sub_matrices[i].height * sub_matrices[i].width;
		double *new_data = (double*)malloc(sizeof(double) * length);
		if (new_data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		sub_matrices[i].data = new_data;
		new_data = NULL;
	}
	multiply_matrices(input, &model->weights[0], &sub_matrices[0]);
	add_bias(&sub_matrices[0], &model->biases[0]);
	activate_relu(&sub_matrices[0]);
	for (int i=0; i<model->num_layers-3; i++){
		multiply_matrices(&sub_matrices[i], &model->weights[i+1], &sub_matrices[i+1]);
		add_bias(&sub_matrices[i+1], &model->biases[i+1]);
		activate_relu(&sub_matrices[i+1]);
	}
	multiply_matrices(&sub_matrices[model->num_layers-3], &model->weights[model->num_layers-2], output);
	add_bias(output, &model->biases[model->num_layers-2]);
	for (int i=0; i<model->num_layers-2; i++){
		free(sub_matrices[i].data);
	}
	free(sub_matrices);
	return DENSE_VALID;
}

int train(Dense* model, Matrix* input, Matrix* true_values, int num_epochs, double learning_rate){
	if (input->height != true_values->height){
		return DENSE_INVALID_INPUT_SIZE;
	}
	if (model->weights[0].height != input->width){
		return DENSE_INVALID_INPUT_SIZE;
	}
	if (true_values->width != model->weights[model->num_layers-2].width){
		return DENSE_INVALID_INPUT_SIZE;
	}
	Matrix* activations = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-1));
	Matrix* errors = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-1));
	Matrix* weight_updates = (Matrix*)malloc(sizeof(Matrix)*(model->num_layers-1));
	if (activations == NULL || errors == NULL || weight_updates == NULL){
		return DENSE_MALLOC_FAILED;
	}
	for (int i=0; i<model->num_layers-1; i++){
		activations[i].height = 1;
		activations[i].width = model->weights[i].width;
		int length = activations[i].height * activations[i].width;
		double *new_data = (double*)malloc(sizeof(double) * length);
		if (new_data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		activations[i].data = new_data;
		new_data = NULL;
	}
	for (int i=0; i<model->num_layers-1; i++){
		errors[i].height = 1;
		errors[i].width = model->weights[i].width;
		double *new_data = (double*)malloc(sizeof(double) * errors[i].width);
		if (new_data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		errors[i].data = new_data;
		new_data = NULL;
	}
	for (int i=0; i<model->num_layers-1; i++){
		weight_updates[i].height = model->weights[i].height;
		weight_updates[i].width = model->weights[i].width;
		int length = weight_updates[i].height * weight_updates[i].width;
		double *new_data = (double*)malloc(sizeof(double) * length);
		if (new_data == NULL){
			return DENSE_MALLOC_FAILED;
		}
		weight_updates[i].data = new_data;
		new_data = NULL;
	}
	Matrix sub_input = {0};
	create_random_matrix(&sub_input, 1, input->width);
	int* indices = (int*)malloc(sizeof(int)*input->height);
	if (indices == NULL){
		return DENSE_MALLOC_FAILED;
	}
	for (int i=0; i<input->height; i++){
		indices[i] = i;
	}
	for (int epoch=0; epoch<num_epochs; epoch++){
		//shuffle indices so training without repeat
		shuffle(indices, input->height);
		for (int x=0; x<input->height; x++){
			for (int i=0; i<input->width; i++){
				sub_input.data[i] = input->data[input->width*indices[x]+i];
			}
			//Ok sub-matrices constructed to save activation values
			//perform forward pass
			multiply_matrices(&sub_input, &model->weights[0], &activations[0]);
			add_bias(&activations[0], &model->biases[0]);
			activate_relu(&activations[0]);
			for (int i=0; i<model->num_layers-3; i++){
				multiply_matrices(&activations[i], &model->weights[i+1], &activations[i+1]);
				add_bias(&activations[i+1], &model->biases[i+1]);
				activate_relu(&activations[i+1]);
			}
			multiply_matrices(&activations[model->num_layers-3], &model->weights[model->num_layers-2], &activations[model->num_layers-2]);
			add_bias(&activations[model->num_layers-2], &model->biases[model->num_layers-2]);

			//last layer error calculation, no relu
			for (int j=0; j<activations[model->num_layers-2].width; j++){
				errors[model->num_layers-2].data[j] = (2.0/model->weights[model->num_layers-2].width) * (activations[model->num_layers-2].data[j] - true_values->data[true_values->width*indices[x]+j]);
			}

			//hidden layer error calculations, with relu
			for (int i=model->num_layers-3; i>=0; i--){
				for (int j=0; j<errors[i].width; j++){
					double total_error = 0.0;
					for (int k=0; k<activations[i+1].width; k++){
						int relu_prime = (activations[i].data[j] > 0) ? 1 : 0;
						total_error += errors[i+1].data[k] * relu_prime * model->weights[i+1].data[j*activations[i+1].width+k];
					}
					errors[i].data[j] = total_error;
				}
			}

			//weight updates, use activations from the layer before
			for (int i=model->num_layers-3; i>=0; i--){
				for (int j=0; j<weight_updates[i+1].width; j++){
					for (int k=0; k<activations[i].width; k++){
						weight_updates[i+1].data[k*weight_updates[i+1].width+j] = errors[i+1].data[j] * activations[i].data[k];
					}
				}
			}

			//final weight update, use input as "activation"
			for (int j=0; j<weight_updates[0].width; j++){
				for (int k=0; k<sub_input.width; k++){
					weight_updates[0].data[k*weight_updates[0].width+j] = errors[0].data[j] * sub_input.data[k];
				}
			}
		
			//multiply updates by learning rate
			for (int i=0; i<model->num_layers-1; i++){
				multiply_matrix_by_scalar(&weight_updates[i], learning_rate * -1, &weight_updates[i]);
				multiply_matrix_by_scalar(&errors[i], learning_rate * -1, &errors[i]);
			}

			//actually update matrices
			for (int i=0; i<model->num_layers-1; i++){
				add_matrices(&model->weights[i], &weight_updates[i], &model->weights[i]);
				add_matrices(&model->biases[i], &errors[i], &model->biases[i]);
			}
		}
		printf("Epoch %d completed\n", epoch+1);
	}
	for (int i=0; i<model->num_layers-1; i++) {
		free(activations[i].data);
		free(errors[i].data);
		free(weight_updates[i].data);
	}
	free(activations);
	free(errors);
	free(weight_updates);
	free(sub_input.data);
	free(indices);
	return DENSE_VALID;
}

int compute_mse(Matrix* true_vals, Matrix* predicted_vals, double* mse){
	if (true_vals->width != predicted_vals->width || true_vals->height != predicted_vals->height){
		return DENSE_INVALID_INPUT_SIZE;
	}
	Matrix sub_matrix = {0};
	double* data = (double*)malloc(sizeof(double)*predicted_vals->width * predicted_vals->height);
	if (data == NULL){
		return DENSE_MALLOC_FAILED;
	}
	sub_matrix.width = predicted_vals->width; 
	sub_matrix.height = predicted_vals->height; 
	sub_matrix.data = data;
	multiply_matrix_by_scalar(predicted_vals, -1.0, &sub_matrix);
	add_matrices(true_vals, &sub_matrix, &sub_matrix);
	double* results = (double*)malloc(sizeof(double)*sub_matrix.height);
	for (int i=0; i<sub_matrix.height; i++){
		double total_error = 0;
		for (int j=0; j<sub_matrix.width; j++){
			total_error += sub_matrix.data[sub_matrix.width*i+j] * sub_matrix.data[sub_matrix.width*i+j];
		}
		total_error /= sub_matrix.width;
		results[i] = total_error; 
	}
	double total_error = 0;
	for (int i=0; i<sub_matrix.height; i++){
		total_error += results[i];
	}
	total_error /= sub_matrix.height;
	*mse = total_error;

	free(sub_matrix.data);
	free(results);
	return DENSE_VALID;
}

void free_dense_model(Dense* model){
	for (int i=0; i<model->num_layers-1; i++){
		free(model->weights[i].data);
		free(model->biases[i].data);
	}
	free(model->weights);
	free(model->biases);
}

void print_weights(Dense* model, int precision){
	for (int i=0; i<model->num_layers-1; i++){
		printf("Layer %d to %d:\n", i, i+1);
		print_matrix(&model->weights[i], precision); 
		if (i != model->num_layers - 2){
			printf("\n");
		}
	}
}

void print_biases(Dense* model, int precision){
	for (int i=0; i<model->num_layers-1; i++){
		printf("Layer %d to %d:\n", i, i+1);
		print_matrix(&model->biases[i], precision); 
		if (i != model->num_layers - 2){
			printf("\n");
		}
	}
}

