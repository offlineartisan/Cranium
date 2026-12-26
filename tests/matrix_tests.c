#include "../src/std_includes.h"
#include "../src/matrix.h"

int main(){
    float* A_data = (float*)malloc(sizeof(float*) * 3 * 3);
    int i, j;
    for (i = 0; i < 3; i++){
        for (j = 0; j < 3; j++){
            A_data[i * 3 + j] = i + j;
        }
    }

    float* B_data = (float*)malloc(sizeof(float) * 3 * 4);
    for (i = 0; i < 3; i++){
        for (j = 0; j < 4; j++){
            B_data[i * 4 + j] = i + j;
        }
    }

    // test creation
    Matrix* A = createMatrix(3, 3, A_data);
    Matrix* B = createMatrix(3, 4, B_data);

    // test batch creation
    float** C_data = (float**)malloc(sizeof(float*) * 20);
    for (i = 0; i < 20; i++){
        C_data[i] = (float*)malloc(sizeof(float) * 2);
        for (j = 0; j < 2; j++){
            C_data[i][j] = 2;
        }
    }
    DataSet* C = createDataSet(20, 2, C_data);
    DataSet** batches = createBatches(C, 6);
    for (i = 0; i < 6; i++){
        assert(batches[i]->rows == 3 + (i < 2 ? 1 : 0));
    }

    // test transpose
    Matrix* transposed = transpose(B);
    assert(transposed->rows == 4 && transposed->cols == 3);
    assert(getMatrix(transposed, 0, 1) == getMatrix(B, 1, 0));

    // test addition
    Matrix* sum = add(A, A);
    assert(sum != NULL);
    assert(sum->rows == A->rows);
    assert(sum->cols == A->cols);
    assert(getMatrix(sum, 0, 0) == 0);
    assert(getMatrix(sum, 2, 2) == 8);

    // test multiplication
    Matrix* product = multiply(A, B);
    assert(product != NULL);
    assert(product->rows == A->rows);
    assert(product->cols == B->cols);
    assert(getMatrix(product, 0, 0) == 5);
    assert(getMatrix(product, 2, 3) == 38);

    // test multiply and multiplyInto across edge and blocked shapes
    size_t shapes[4][3] = {{1, 19, 17}, {13, 19, 1}, {8, 68, 16}, {11, 70, 19}};
    for (int s = 0; s < 4; s++){
        size_t sm = shapes[s][0], sk = shapes[s][1], sn = shapes[s][2];
        Matrix* ma = createMatrixZeroes(sm, sk);
        Matrix* mb = createMatrixZeroes(sk, sn);
        Matrix* mc = createMatrixZeroes(sm, sn);
        for (size_t r = 0; r < sm * sk; r++){
            ma->data[r] = (float)((int)(r % 11) - 5) * 0.25f;
        }
        for (size_t r = 0; r < sk * sn; r++){
            mb->data[r] = (float)((int)(r % 13) - 6) * 0.25f;
        }
        multiplyInto(ma, mb, mc);
        Matrix* md = multiply(ma, mb);
        for (size_t r = 0; r < sm; r++){
            for (size_t c = 0; c < sn; c++){
                float expected = 0.0f;
                for (size_t k = 0; k < sk; k++){
                    expected += getMatrix(ma, r, k) * getMatrix(mb, k, c);
                }
                assert(getMatrix(mc, r, c) == expected);
                assert(getMatrix(md, r, c) == expected);
            }
        }
        destroyMatrix(ma);
        destroyMatrix(mb);
        destroyMatrix(mc);
        destroyMatrix(md);
    }

    // test hadamard
    Matrix* hadamardProduct = hadamard(A, A);
    assert(getMatrix(hadamardProduct, 1, 2) == getMatrix(A, 1, 2) * getMatrix(A, 1, 2));

    // test copy
    Matrix* copied = copy(A);
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->rows; j++){
            assert(getMatrix(copied, i, j) == getMatrix(A, i, j));
        }
    }

#ifndef CRANIUM_USE_CBLAS
    // Reusing the left input must retain the original read/write order.
    Matrix* left = createMatrixZeroes(8, 8);
    Matrix* identity = createMatrixZeroes(8, 8);
    for (int k = 0; k < 8; k++) identity->data[9 * k] = 1.0f;
    for (int k = 0; k < 64; k++) left->data[k] = (float)(k + 1);
    multiplyInto(left, identity, left);
    for (int k = 0; k < 64; k++) assert(left->data[k] == (float)(k + 1));
    destroyMatrix(identity);
    destroyMatrix(left);
#endif

    // test conversion
    float** datasetData = (float**)malloc(sizeof(float*) * 3);
    datasetData[0] = (float*)malloc(sizeof(float) * 3);
    datasetData[1] = (float*)malloc(sizeof(float) * 3);
    datasetData[2] = (float*)malloc(sizeof(float) * 3);
    datasetData[0][0] = 1;
    datasetData[1][1] = 1;
    datasetData[2][2] = 1;
    DataSet* ds = createDataSet(3, 3, datasetData);
    Matrix* mds = dataSetToMatrix(ds);
    for (i = 0; i < 3; i++){
        for (j = 0; j < 3; j++){
            assert(ds->data[i][j] == getMatrix(mds, i, j));
        }
    }

    // test destroy
    destroyMatrix(A);
    destroyMatrix(B);
    destroyDataSet(C);
    destroyDataSet(ds);
    destroyMatrix(mds);
    for (i = 0; i < 6; i++){
        free(batches[i]);
    }
    free(batches);
    destroyMatrix(transposed);
    destroyMatrix(sum);
    destroyMatrix(product);
    destroyMatrix(hadamardProduct);
    destroyMatrix(copied);

    return 0;
}