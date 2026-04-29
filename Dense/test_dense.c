#include "dense.h"
#include "../Matrix/matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(){
	srand(time(NULL));

	Dense model = {0};
	int layers[] = {4,200,2};

	Matrix input = {0};
	Matrix output = {0};
	Matrix true_labels = {0};

	create_dense_model(&model, layers, 3);
	create_random_matrix(&input, 300, 4);
	create_random_matrix(&output, 300, 2);
	create_random_matrix(&true_labels, 300, 2);

	printf("\n-------- Inputs --------\n");
	print_matrix(&input, 3);
	printf("\n-------- True Values --------\n");
	print_matrix(&true_labels, 3);
	printf("\n");
	if (predict(&model, &input, &output) == DENSE_INVALID_INPUT_SIZE){
		printf("Prediction of model and matrix failed\n");
	} else {
		printf("Prediction of model succeeded\n");
	}
	printf("\n-------- Output --------\n");
	print_matrix(&output, 3);
	printf("\n");

	train(&model, &input, &true_labels, 200, 0.0005);

	for (int i=0; i<model.num_layers-1; i++){
		free(model.weights[i].data);
		free(model.biases[i].data);
	}
	free(model.weights);
	free(model.biases);

	free(input.data);
	free(output.data);
	free(true_labels.data);
}
