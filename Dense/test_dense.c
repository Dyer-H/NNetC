#include "dense.h"
#include "../Matrix/matrix.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

Matrix read_into_matrix_from_csv(char* filename){
	Matrix mat = {0};
	FILE* data = fopen(filename, "r");
	if (data == NULL){
		printf("Failed to open file\n");
		return mat;
	}
	char buffer[1024];
	int initial_column_count = 0;
	int curr_column_count = 0;
	int row_count = 0;
	//first go is to count the number of elements (both row and column)
	while (fgets(buffer, sizeof(buffer), data)){
		char *token = strtok(buffer, ","); 
		curr_column_count = 0; 
		while (token != NULL){
			if (row_count == 0){
				initial_column_count++;
			}
			curr_column_count++;
			token = strtok(NULL, ",");
		}
		row_count++;
		if(curr_column_count != initial_column_count){
			printf("Row %d does not contain the same number of columns as Row 1\n", row_count);
			return mat;
		}
	}
	fclose(data);

	double* mat_data = (double*)malloc(sizeof(double) * row_count * initial_column_count);
	if (mat_data == NULL){
		return mat;
	}
	mat.height = row_count;
	mat.width = initial_column_count;
	mat.data = mat_data;
	mat_data = NULL;

	data = fopen(filename, "r");
	if (data == NULL){
		printf("Failed to open file\n");
		return mat;
	}

	//second go populates matrix
	int curr_index = 0;
	while (fgets(buffer, sizeof(buffer), data)){
		char *token = strtok(buffer, ","); 
		mat.data[curr_index] = atof(token);
		while (token != NULL){
			curr_index++;
			token = strtok(NULL, ",");
			if (token != NULL){
				mat.data[curr_index] = atof(token);
			}
		}
	}
	return mat;
}

int write_predictions_to_file(Matrix* predictions){
	FILE* preds = fopen("predsC.csv", "w");
	if (preds == NULL){
		return -1;
	}
	for (int i=0; i<predictions->height; i++){
		fprintf(preds, "%f\n", predictions->data[i]);
	}
	fclose(preds);
	return 0; 
}

int main(){
	srand(time(NULL));

	Matrix inputs = read_into_matrix_from_csv("train.csv");
	Matrix true_values = read_into_matrix_from_csv("labels.csv");
	Matrix predictions = {0};
	double* prediction_data = (double*)malloc(sizeof(double)*true_values.width*true_values.height);

	predictions.height = true_values.height;
	predictions.width = true_values.width; 
	predictions.data = prediction_data; 

	Dense model = {0};
	int model_layers[] = {28, 66, 66, 66, 1};
	
	create_dense_model(&model, model_layers, 5);
	train(&model, &inputs, &true_values, 1000, 0.0005);
	predict(&model, &inputs, &predictions);

	double mse;
	compute_mse(&true_values, &predictions, &mse);
	printf("Mean Squared Error: %f\n", mse);
	write_predictions_to_file(&predictions);

	free(inputs.data);
	free(true_values.data);
	free(predictions.data);
	free_dense_model(&model);
	return 0;
}
