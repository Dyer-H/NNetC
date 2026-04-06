#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
	int width;
	int height;
	double* data;
} Matrix;

typedef enum {
	VALID,
	INVALID_CREATE_SIZE,
	INVALID_RESULT_SIZE,
	INCOMPATIBLE_SIZES
} MatrixError;

//Function creates a matrix.
//Returns VALID flag on success.
//Returns INVALID_SIZE flag on failure.
//Programmer must ensure data contained in data variable is valid.
//Also must ensure that size is correct.
//Uses the same pointer for the data as is passed in.
//Should set external data pointer to null after creation.
int create_matrix(Matrix* matrix, int height, int width, double* data, int data_size);

//Function attempts to add two matrices.
//Returns VALID flag on success.
//Returns INCOMPATIBLE_SIZES flag when input matrix sizes are incompatible.
//Returns INVALID_RESULT_SIZE flag when result matrix is the wrong size.
//Result matrix must have space allocated for data member.
int add_matrices(Matrix* matrix_A, Matrix* matrix_B, Matrix* result_matrix);

//Function attempts to multiply two matrices.
//Returns VALID flag on success.
//Returns INCOMPATIBLE_SIZES flag when input matrix sizes are incompatible.
//Returns INVALID_RESULT_SIZE flag when result matrix is the wrong size.
//Does A X B, order still matters.
//Result matrix must have space allocated for data member.
int multiply_matrices(Matrix* matrix_A, Matrix* matrix_B, Matrix* result_matrix);

//Function attempt to multiply a matrix by a scalar.
//Returns VALID flag on success.
//Returns INVALID_RESULT_SIZE flag when result matrix is the wrong size.
//Result matrix must have space allocated for data member.
int multiply_matrix_by_scalar(Matrix* matrix, double scalar, Matrix* result_matrix);

//Function prints the matrix row by row.
//Prints each element to "precision" decimal places.
void print_matrix(Matrix* matrix, int precision);

#endif
