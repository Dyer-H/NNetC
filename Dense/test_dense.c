#include "dense.h"
#include "../Matrix/matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(){
	srand(time(NULL));

	Dense model = {0};
	int layers[] = {2,3,2};

	Matrix input = {0};
	Matrix output = {0};
	Matrix true_labels = {0};

	create_dense_model(&model, layers, 3);
	create_random_matrix(&input, 1, 2);
	create_random_matrix(&output, 1, 2);
	create_random_matrix(&true_labels, 1, 2);

	printf("\n-------- Inputs --------\n");
	print_matrix(&input, 6);
	printf("\n-------- True Values --------\n");
	print_matrix(&true_labels, 6);
	printf("\n-------- Weights --------\n");
	print_weights(&model, 6);
	printf("\n-------- Biases --------\n");
	print_biases(&model, 6);
	printf("\n");
	if (predict(&model, &input, &output) == DENSE_INVALID_INPUT_SIZE){
		printf("Prediction of model and matrix failed\n");
	} else {
		printf("Prediction of model succeeded\n");
	}
	printf("\n-------- Output --------\n");
	print_matrix(&output, 6);
	printf("\n");

	printf("-------- Training Log --------\n");
	train(&model, &input, &true_labels);
	printf("\n");
}
