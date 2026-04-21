#include "matrix.h"
#include <stdlib.h>
#include <stdio.h>

int create_matrix(Matrix* matrix, int height, int width, double* data, int data_size){
	int size_checker = height * width;
	if (size_checker != data_size){
		return MATRIX_INVALID_CREATE_SIZE;
	}
	matrix->width = width;
	matrix->height = height;
	matrix->data = data;
	return MATRIX_VALID;
}

int create_random_matrix(Matrix* matrix, int height, int width){
	matrix->height = height;
	matrix->width = width;
	int length = height * width;
	matrix->data = (double*)malloc(sizeof(double) * length);
	if (matrix->data == NULL){
		return MATRIX_MALLOC_FAILED;
	}
	for (int i=0; i<length; i++){
		matrix->data[i] = (double)rand()/(double)RAND_MAX;
	}
	return MATRIX_VALID;
}

int add_matrices(Matrix* matrix_A, Matrix* matrix_B, Matrix* result_matrix){
	if (matrix_A->width != matrix_B->width || matrix_A->height != matrix_B->height){
		return MATRIX_INCOMPATIBLE_SIZES;
	}
	if (result_matrix->width != matrix_A->width || result_matrix->height != matrix_A->height){
		return MATRIX_INVALID_RESULT_SIZE;
	}
	for (int i=0; i<matrix_A->width * matrix_A->height; i++){
		result_matrix->data[i] = matrix_A->data[i] + matrix_B->data[i];
	}
	return MATRIX_VALID;
}

int multiply_matrices(Matrix* matrix_A, Matrix* matrix_B, Matrix* result_matrix){
	if (matrix_A->width != matrix_B->height){
		return MATRIX_INCOMPATIBLE_SIZES;
	}
	if (result_matrix->height != matrix_A->height || result_matrix->width != matrix_B->width){
		return MATRIX_INVALID_RESULT_SIZE;
	}
	for (int i=0; i<result_matrix->height; i++){
		for (int j=0; j<result_matrix->width; j++){
			//could maybe sub for dot product function
			double result = 0;
			for (int k=0; k<matrix_A->width; k++){
				result += matrix_A->data[i*matrix_A->width+k] * matrix_B->data[k*matrix_B->width+j];
			}
			result_matrix->data[i*result_matrix->width+j] = result;
		}
	}
	return MATRIX_VALID;
}

int multiply_matrix_by_scalar(Matrix* matrix, double scalar, Matrix* result_matrix){
	if (matrix->width != result_matrix->width || matrix->height != result_matrix->height){
		return MATRIX_INVALID_RESULT_SIZE; 
	}
	for (int i=0; i<matrix->width * matrix->height; i++){
		result_matrix->data[i] = matrix->data[i] * scalar;
	}
	return MATRIX_VALID;
}

void print_matrix(Matrix* matrix, int precision){
	for (int i=0; i<matrix->height; i++){
		printf("[");
		int index = i * matrix->width;
		for (int j=0; j<matrix->width; j++){
			if (j != (matrix->width - 1)){
				printf("%.*f, ", precision, matrix->data[index + j]);
			} else {
				printf("%.*f]\n", precision, matrix->data[index + j]);
			}
		}
	}
}
