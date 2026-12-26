#include "std_includes.h"
#include <stdint.h>

#ifndef MATRIX_H
#define MATRIX_H

/* Uncomment the below line to use CBLAS */
// #define CRANIUM_USE_CBLAS
#ifdef CRANIUM_USE_CBLAS
#include <cblas.h>
#endif

// represents user-supplied training data
typedef struct DataSet_ {
    size_t rows;
    size_t cols;
    float** data;
} DataSet;

// represents a matrix of data in row-major order
typedef struct Matrix_ {
    size_t rows;
    size_t cols;
    float* data;
} Matrix;

// create dataset given user data
static DataSet* createDataSet(size_t rows, size_t cols, float** data);

// uses memory of the original data to split dataset into batches
static DataSet** createBatches(DataSet* allData, int numBatches);

// split a dataset into row matrices
static Matrix** splitRows(DataSet* dataset);

// shuffle two datasets, maintaining alignment between their rows
static void shuffleTogether(DataSet* A, DataSet* B);

// destroy dataset
static void destroyDataSet(DataSet* dataset);

// convert dataset to matrix
static Matrix* dataSetToMatrix(DataSet* dataset);

// creates a matrix given data
static Matrix* createMatrix(size_t rows, size_t cols, float* data);

// creates a matrix zeroed out
static Matrix* createMatrixZeroes(size_t rows, size_t cols);

// get an element of a matrix
static float getMatrix(Matrix* mat, size_t row, size_t col);

// set an element of a matrix
static void setMatrix(Matrix* mat, size_t row, size_t col, float val);

// sets the values in $to equal to values in $from
static void copyValuesInto(Matrix* from, Matrix* to);

// prints the entries of a matrix
static void printMatrix(Matrix* input);

// sets each entry in matrix to 0
static void zeroMatrix(Matrix* orig);

// returns transpose of matrix
static Matrix* transpose(Matrix* orig);

// transposes matrix and places data into $origT
static void transposeInto(Matrix* orig, Matrix* origT);

// adds two matrices and returns result
static Matrix* add(Matrix* A, Matrix* b);

// adds $from to $to and places result in $to
static void addTo(Matrix* from, Matrix* to);

// adds $B, a row vector, to each row of $A
static Matrix* addToEachRow(Matrix* A, Matrix* B);

// multiplies every element of $orig by $C
static void scalarMultiply(Matrix* orig, float c);

// multiplies $A and $B (ordering: AB) and returns product matrix
static Matrix* multiply(Matrix* A, Matrix* B);

// multiplies $A and $B (ordering: AB) and places values into $into
static void multiplyInto(Matrix* A, Matrix* B, Matrix* into);

// element-wise multiplcation
static Matrix* hadamard(Matrix* A, Matrix* B);

// places values of hadamard product of $A and $B into $into
static void hadamardInto(Matrix* A, Matrix* B, Matrix* into);

// returns a shallow copy of input matrix
static Matrix* copy(Matrix* orig);

// returns 1 if matrices are equal, 0 otherwise
static int equals(Matrix* A, Matrix* B);

// frees a matrix and its data
static void destroyMatrix(Matrix* matrix);


/*
    Begin functions.
*/

static DataSet* createDataSet(size_t rows, size_t cols, float** data){
    DataSet* dataset = (DataSet*)malloc(sizeof(DataSet));
    dataset->rows = rows;
    dataset->cols = cols;
    dataset->data = data;
    return dataset;
}

DataSet** createBatches(DataSet* allData, int numBatches){
    DataSet** batches = (DataSet**)malloc(sizeof(DataSet*) * numBatches);
    int remainder = allData->rows % numBatches;
    int i;
    int curRow = 0;
    for (i = 0; i < numBatches; i++){
        size_t batchSize = allData->rows / numBatches;
        if (remainder-- > 0){
            batchSize++;
        }
        batches[i] = createDataSet(batchSize, allData->cols, allData->data + curRow);
        curRow += batchSize;
    }
    return batches;
}

static Matrix** splitRows(DataSet* dataset){
    Matrix** rows = (Matrix**)malloc(sizeof(Matrix*) * dataset->rows);
    int i;
    for (i = 0; i < dataset->rows; i++){
        rows[i] = createMatrix(1, dataset->cols, dataset->data[i]);
    }
    return rows;
}

void shuffleTogether(DataSet* A, DataSet* B){
    assert(A->rows == B->rows);
    int i;
    for (i = 0; i < A->rows - 1; i++){
        size_t j = i + rand() / (RAND_MAX / (A->rows - i) + 1);
        float* tmpA = A->data[j];
        A->data[j] = A->data[i];
        A->data[i] = tmpA;
        float* tmpB = B->data[j];
        B->data[j] = B->data[i];
        B->data[i] = tmpB;
    }
}

static void destroyDataSet(DataSet* dataset){
    int i;
    for (i = 0; i < dataset->rows; i++){
        free(dataset->data[i]);
    }
    free(dataset->data);
    free(dataset);
}

static Matrix* dataSetToMatrix(DataSet* dataset){
    Matrix* convert = (Matrix*)malloc(sizeof(Matrix));
    convert->rows = dataset->rows;
    convert->cols = dataset->cols;
    convert->data = (float*)malloc(sizeof(float) * dataset->rows * dataset->cols);
    int i, j;
    for (i = 0; i < dataset->rows; i++){
        for (j = 0; j < dataset->cols; j++){
            setMatrix(convert, i, j, dataset->data[i][j]);
        }
    }
    return convert;
}

Matrix* createMatrix(size_t rows, size_t cols, float* data){
    assert(rows > 0 && cols > 0);
    Matrix* matrix = (Matrix*)malloc(sizeof(Matrix));
    matrix->rows = rows;
    matrix->cols = cols;
    matrix->data = data;
    return matrix;
}

Matrix* createMatrixZeroes(size_t rows, size_t cols){
    assert(rows > 0 && cols > 0);
    Matrix* matrix = (Matrix*)malloc(sizeof(Matrix));
    matrix->rows = rows;
    matrix->cols = cols;
    float* data = (float*)calloc(rows * cols, sizeof(float));
    matrix->data = data;
    return matrix;
}

static float getMatrix(Matrix* mat, size_t row, size_t col){
    return mat->data[row * mat->cols + col];
}

static void setMatrix(Matrix* mat, size_t row, size_t col, float val){
    mat->data[row * mat->cols + col] = val;
}

void copyValuesInto(Matrix* from, Matrix* to){
    assert(from->rows == to->rows && from->cols == to->cols);
    memcpy(to->data, from->data, sizeof(float) * to->rows * to->cols);
}

void printMatrix(Matrix* input){
    int i, j;
    for (i = 0; i < input->rows; i++){
        printf("\n");
        for (j = 0; j < input->cols; j++){
            printf("%.2f ", getMatrix(input, i, j));
        }
    }
    printf("\n");
}

void zeroMatrix(Matrix* orig){
    memset(orig->data, 0, orig->rows * orig->cols * sizeof(float));
}

Matrix* transpose(Matrix* orig){
    float* data = (float*)malloc(sizeof(float) * orig->rows * orig->cols);
    Matrix* transpose = createMatrix(orig->cols, orig->rows, data);
    int i, j;
    for (i = 0; i < orig->rows; i++){
        for (j = 0; j < orig->cols; j++){
            setMatrix(transpose, i, j, getMatrix(orig, i, j));
        }
    }
    return transpose;
}

void transposeInto(Matrix* orig, Matrix* origT){
    assert(orig->rows == origT->cols && orig->cols == origT->rows);
    int i, j;
    for (i = 0; i < orig->rows; i++){
        for (j = 0; j < orig->cols; j++){
            setMatrix(origT, j, i, getMatrix(orig, i, j));
        }
    }
}

Matrix* add(Matrix* A, Matrix* B){
    assert(A->rows == B->rows && A->cols == B->cols);
    float* data = (float*)malloc(sizeof(float) * A->rows * B->rows);
    Matrix* result = createMatrix(A->rows, A->cols, data);
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->cols; j++){
            setMatrix(result, i, j, getMatrix(B, i, j) + getMatrix(A, i, j));
        }
    }
    return result;
}

void addTo(Matrix* from, Matrix* to){
    assert(from->rows == to->rows && from->cols == to->cols);
    int i, j;
    for (i = 0; i < from->rows; i++){
        for (j = 0; j < from->cols; j++){
            setMatrix(to, i, j, getMatrix(from, i, j) + getMatrix(to, i, j));
        }
    }
}

// add B to each row of A
Matrix* addToEachRow(Matrix* A, Matrix* B){
    assert(A->cols == B->cols && B->rows == 1);
    float* data = (float*)malloc(sizeof(float) * A->rows * A->cols);
    Matrix* result = createMatrix(A->rows, A->cols, data);
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->cols; j++){
            setMatrix(result, i, j, getMatrix(A, i, j) + getMatrix(B, 0, j));
        }
    }
    return result;
}

void scalarMultiply(Matrix* orig, float c){
    int i, j;
    for (i = 0; i < orig->rows; i++){
        for (j = 0; j < orig->cols; j++){
            setMatrix(orig, i, j, getMatrix(orig, i, j) * c);
        }
    }
}

static int craniumOverlaps(const Matrix* a, const Matrix* b){
#ifdef UINTPTR_MAX
    uintptr_t x = (uintptr_t)a->data, y = (uintptr_t)b->data;
    return x <= y ? y - x < a->rows * a->cols * sizeof(float)
                  : x - y < b->rows * b->cols * sizeof(float);
#else
    return 1;
#endif
}

static void craniumMatmulF32(const float* restrict a, const float* restrict b,
                             float* restrict c, size_t M, size_t K, size_t N){
    if (N == 1){
        for (size_t i = 0; i < M; i++){
            const float* restrict a_row = a + i * K;
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++){
                sum += a_row[k] * b[k];
            }
            c[i] = sum;
        }
        return;
    }

    if (M == 1){
        memset(c, 0, sizeof(float) * N);
        size_t k = 0;
        for (; k + 4 <= K; k += 4){
            float a0 = a[k + 0];
            float a1 = a[k + 1];
            float a2 = a[k + 2];
            float a3 = a[k + 3];
            const float* restrict b0 = b + (k + 0) * N;
            const float* restrict b1 = b + (k + 1) * N;
            const float* restrict b2 = b + (k + 2) * N;
            const float* restrict b3 = b + (k + 3) * N;
            for (size_t j = 0; j < N; j++){
                float acc = c[j];
                acc += a0 * b0[j];
                acc += a1 * b1[j];
                acc += a2 * b2[j];
                acc += a3 * b3[j];
                c[j] = acc;
            }
        }
        for (; k < K; k++){
            float ak = a[k];
            const float* restrict bk = b + k * N;
            for (size_t j = 0; j < N; j++){
                c[j] += ak * bk[j];
            }
        }
        return;
    }

    memset(c, 0, sizeof(float) * M * N);

    const size_t KB = 64;
    float bp[64 * 8];
    for (size_t k0 = 0; k0 < K; k0 += KB){
        size_t k_len = k0 + KB < K ? KB : K - k0;
        size_t j = 0;
        for (; j + 8 <= N; j += 8){
            for (size_t kk = 0; kk < k_len; kk++){
                memcpy(bp + kk * 8, b + (k0 + kk) * N + j, sizeof(float) * 8);
            }
            size_t i = 0;
            for (; i + 4 <= M; i += 4){
                const float* restrict a0 = a + (i + 0) * K + k0;
                const float* restrict a1 = a + (i + 1) * K + k0;
                const float* restrict a2 = a + (i + 2) * K + k0;
                const float* restrict a3 = a + (i + 3) * K + k0;
                float* restrict c0 = c + (i + 0) * N + j;
                float* restrict c1 = c + (i + 1) * N + j;
                float* restrict c2 = c + (i + 2) * N + j;
                float* restrict c3 = c + (i + 3) * N + j;
                float r0[8], r1[8], r2[8], r3[8];
                for (size_t jj = 0; jj < 8; jj++){
                    r0[jj] = c0[jj];
                    r1[jj] = c1[jj];
                    r2[jj] = c2[jj];
                    r3[jj] = c3[jj];
                }
                for (size_t kk = 0; kk < k_len; kk++){
                    float a0k = a0[kk];
                    float a1k = a1[kk];
                    float a2k = a2[kk];
                    float a3k = a3[kk];
                    const float* restrict bpk = bp + kk * 8;
                    for (size_t jj = 0; jj < 8; jj++){
                        float bkj = bpk[jj];
                        r0[jj] += a0k * bkj;
                        r1[jj] += a1k * bkj;
                        r2[jj] += a2k * bkj;
                        r3[jj] += a3k * bkj;
                    }
                }
                for (size_t jj = 0; jj < 8; jj++){
                    c0[jj] = r0[jj];
                    c1[jj] = r1[jj];
                    c2[jj] = r2[jj];
                    c3[jj] = r3[jj];
                }
            }
            for (; i < M; i++){
                const float* restrict ai = a + i * K + k0;
                float* restrict ci = c + i * N + j;
                float ri[8];
                for (size_t jj = 0; jj < 8; jj++){
                    ri[jj] = ci[jj];
                }
                for (size_t kk = 0; kk < k_len; kk++){
                    float aik = ai[kk];
                    const float* restrict bpk = bp + kk * 8;
                    for (size_t jj = 0; jj < 8; jj++){
                        ri[jj] += aik * bpk[jj];
                    }
                }
                for (size_t jj = 0; jj < 8; jj++){
                    ci[jj] = ri[jj];
                }
            }
        }
        if (j < N){
            size_t j_rem = N - j;
            for (size_t i = 0; i < M; i++){
                const float* restrict ai = a + i * K + k0;
                float* restrict ci = c + i * N + j;
                for (size_t kk = 0; kk < k_len; kk++){
                    float aik = ai[kk];
                    const float* restrict bk = b + (k0 + kk) * N + j;
                    for (size_t jj = 0; jj < j_rem; jj++){
                        ci[jj] += aik * bk[jj];
                    }
                }
            }
        }
    }
}

Matrix* multiply(Matrix* A, Matrix* B){
    assert(A->cols == B->rows);
    float* data = (float*)malloc(sizeof(float) * A->rows * B->cols);
    Matrix* result = createMatrix(A->rows, B->cols, data);
    multiplyInto(A, B, result);
    return result;
}

void multiplyInto(Matrix* A, Matrix* B, Matrix* into){
    assert(A->cols == B->rows);
    assert(A->rows == into->rows && B->cols == into->cols);
#ifdef CRANIUM_USE_CBLAS
    zeroMatrix(into);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, A->rows, B->cols
    , A->cols, 1, A->data, A->cols, B->data, B->cols, 1, into->data, into->cols);
    return;
#endif
    if (!A->rows || !B->cols) return;
    // The packed loop clears its output first. Keep the original traversal
    // when a caller supplies overlapping storage or a short inner dimension.
    if (A->cols >= 8 && !craniumOverlaps(A, into) && !craniumOverlaps(B, into)){
        craniumMatmulF32(A->data, B->data, into->data, A->rows, A->cols, B->cols);
        return;
    }
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < B->cols; j++){
            float sum = 0;
            int k;
            for (k = 0; k < B->rows; k++){
                sum += getMatrix(A, i, k) * getMatrix(B, k, j);
            }
            setMatrix(into, i, j, sum);
        }
    }
}

Matrix* hadamard(Matrix* A, Matrix* B){
    assert(A->rows == B->rows && A->cols == B->cols);
    float* data = (float*)malloc(sizeof(float) * A->rows * A->cols);
    Matrix* result = createMatrix(A->rows, A->cols, data);
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->cols; j++){
            setMatrix(result, i, j, getMatrix(A, i, j) * getMatrix(B, i, j));
        }
    }
    return result;
}

void hadamardInto(Matrix* A, Matrix* B, Matrix* into){
    assert(A->rows == B->rows && A->cols == B->cols);
    assert(A->rows == into->rows && A->cols == into->cols);
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->cols; j++){
            setMatrix(into, i, j, getMatrix(A, i, j) * getMatrix(B, i, j));
        }
    }
}

Matrix* copy(Matrix* orig){
    float* data = (float*)malloc(sizeof(float) * orig->rows * orig->cols);
    memcpy(data, orig->data, sizeof(float) * orig->cols * orig->rows);
    return createMatrix(orig->rows, orig->cols, data);
}

int equals(Matrix* A, Matrix* B){
    if (A->rows != B->rows){
        return 0;
    }
    if (A->cols != B->cols){
        return 0;
    }
    int i, j;
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->cols; j++){
            if (getMatrix(A, i, j) != getMatrix(B, i, j)){
                return 0;
            }
        }
    }
    return 1;
}

void destroyMatrix(Matrix* matrix){
    free(matrix->data);
    free(matrix);
}

#endif