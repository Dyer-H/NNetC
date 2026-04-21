#include "matrix.h"
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

int main(){
	srand(time(NULL));
	Matrix matrix1 = {0};
	Matrix matrix2 = {0};
	Matrix matrix3 = {0};
	Matrix matrix4 = {0};
	Matrix matrix5 = {0};

	double *data1 = (double*)malloc(sizeof(double) * 8);
	data1[0] = 1;
	data1[1] = 2;
	data1[2] = 5;
	data1[3] = 8;
	data1[4] = 6;
	data1[5] = 7;
	data1[6] = 3;
	data1[7] = 1;
	int data1_size = 8;

	double *data2 = (double*)malloc(sizeof(double) * 8);
	data2[0] = 3;
	data2[1] = 6;
	data2[2] = 1;
	data2[3] = 9;
	data2[4] = 4;
	data2[5] = 5;
	data2[6] = 9;
	data2[7] = 1;
	int data2_size = 8;

	double *data3 = (double*)malloc(sizeof(double) * 16);
	double data3_size = 16;

	double *data4 = (double*)malloc(sizeof(double) * 8);
	double data4_size = 8; 

	create_matrix(&matrix1, 2, 4, data1, data1_size);
	create_matrix(&matrix2, 4, 2, data2, data2_size);
	create_matrix(&matrix3, 4, 4, data3, data3_size);
	create_matrix(&matrix4, 2, 4, data4, data4_size);
	create_random_matrix(&matrix5, 6, 6);

	multiply_matrices(&matrix2, &matrix1, &matrix3);
	multiply_matrix_by_scalar(&matrix1, 0.3156, &matrix4);

	//prevent dangling pointers
	data1 = NULL;
	data2 = NULL;
	data3 = NULL;
	data4 = NULL;

	printf("Matrix 1:\n");
	print_matrix(&matrix1, 0);
	printf("\n");

	printf("Matrix 2:\n");
	print_matrix(&matrix2, 0);
	printf("\n");

	printf("Matrix 3: Multiplication of Matrix 1 & 2\n");
	print_matrix(&matrix3, 0);
	printf("\n");

	printf("Matrix 4: Multiplication of Matrix 1 & 0.3156\n");
	print_matrix(&matrix4, 4);
	printf("\n");

	if (add_matrices(&matrix2, &matrix3, &matrix3) == MATRIX_INCOMPATIBLE_SIZES){
		printf("Addition of matrices 2 and 3 failed\n");
	}
	printf("\n");

	printf("Matrix 5: Randomly Generated Matrix\n");
	print_matrix(&matrix5, 4);
	printf("\n");
}
