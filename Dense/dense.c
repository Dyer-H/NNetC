#include "dense.h"
#include "../Matrix/matrix.h"
#include <stdio.h>
#include <stdlib.h>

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
		if (create_random_matrix(&model->biases[i], 1, width) == MATRIX_MALLOC_FAILED){
			return DENSE_MALLOC_FAILED;
		}
		if (create_random_matrix(&model->weights[i], height, width) == MATRIX_MALLOC_FAILED){
			return DENSE_MALLOC_FAILED;
		}
	}
	return DENSE_VALID;
}

static double relu(double input, double activation_threshold){
	if (input >= activation_threshold)
		return input;
	return 0.0; 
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
	for (int i=0; i<model->num_layers-3; i++){
		multiply_matrices(&sub_matrices[i], &model->weights[i+1], &sub_matrices[i+1]);
	}
	multiply_matrices(&sub_matrices[model->num_layers-3], &model->weights[model->num_layers-2], output);
	for (int i=0; i<model->num_layers-2; i++){
		free(sub_matrices[i].data);
	}
	free(sub_matrices);
	return DENSE_VALID;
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
