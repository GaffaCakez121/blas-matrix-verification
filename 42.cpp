#include <iostream>     // For input/output
#include <vector>       // For using dynamic arrays
#include <random>       // For generating random numbers
#include <cmath>        // For mathematical operations like pow
#include <cblas.h>      // For BLAS operations (cblas_dgemm, cblas_dasum)

using namespace std;

// 📌 FUNCTION 1: Generate an N x N matrix with random double values between 0 and 1
vector<double> generateRandomMatrix(int N) {
    // Random number generator with uniform distribution between 0 and 1
    random_device rd;                      // Non-deterministic random seed
    mt19937 gen(rd());                     // Mersenne Twister engine for randomness
    uniform_real_distribution<> dist(0.0, 1.0); // Uniform distribution between 0 and 1

    // Allocate a vector for the N x N matrix and fill with random values
    vector<double> matrix(N * N);
    for (int i = 0; i < N * N; ++i) {
        matrix[i] = dist(gen); // Assign a random value to each element
    }
    return matrix;
}

// 📌 FUNCTION 2: Print an N x N matrix in a readable format
void printMatrix(const vector<double>& matrix, int N) {
    // Iterate through the matrix and print elements
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            cout << matrix[i * N + j] << " ";  // Access element at row i, column j
        }
        cout << "\n";
    }
    cout << "\n";
}

// 📌 FUNCTION 3: Manually compute the matrix product C = A × B
// Matrix multiplication definition: C[i][j] = ∑(A[i][k] * B[k][j])
void manualMatrixMultiplication(const vector<double>& A, const vector<double>& B, vector<double>& C, int N) {
    // Initialize result matrix C with zeros
    for (int i = 0; i < N * N; ++i) {
        C[i] = 0.0;
    }

    // Nested loops for matrix multiplication
    for (int i = 0; i < N; ++i) {               // Iterate over rows of A
        for (int j = 0; j < N; ++j) {           // Iterate over columns of B
            double sum = 0.0;
            for (int k = 0; k < N; ++k) {       // Multiply row of A by column of B
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum; // Assign the computed value to matrix C
        }
    }
}

// 📌 FUNCTION 4: Compute the difference ε = ∑∑|C1[i][j] - C2[i][j]|
// We use BLAS routine cblas_dasum to sum the absolute differences
double computeDifference(const vector<double>& C1, const vector<double>& C2, int N) {
    // Create a difference matrix (C_diff) by element-wise subtraction
    vector<double> diff(N * N);
    for (int i = 0; i < N * N; ++i) {
        diff[i] = abs(C1[i] - C2[i]); // Compute absolute difference
    }

    // Use BLAS function cblas_dasum to sum the absolute differences
    // cblas_dasum(N, X, incX) computes the sum of absolute values in X with increment incX
    return cblas_dasum(N * N, diff.data(), 1);
}

int main() {
    // 📌 STEP 1: Initialize matrix size
    int n = 3; // Example: n=3 → N=2^3 = 8
    int N = pow(2, n); // Calculate N = 2^n

    // 📌 STEP 2: Generate matrices A and B with random values
    vector<double> A = generateRandomMatrix(N);
    vector<double> B = generateRandomMatrix(N);

    // Print matrices (optional - for verification/debugging)
    cout << "Matrix A (size " << N << "x" << N << "):\n";
    printMatrix(A, N);

    cout << "Matrix B (size " << N << "x" << N << "):\n";
    printMatrix(B, N);

    // 📌 STEP 3: Compute product C1 = A × B using BLAS
    // Allocate memory for the result matrix C1
    vector<double> C1(N * N, 0.0);

    // BLAS operation:
    // cblas_dgemm is the general matrix-matrix multiplication routine.
    // We'll compute: C1 = α * A × B + β * C1
    // Parameters:
    // CblasRowMajor - matrices stored in row-major order
    // CblasNoTrans - matrices A and B are not transposed
    // N, N, N - dimensions (N x N) for square matrices
    // alpha = 1.0 - scaling factor for A × B
    // beta = 0.0 - scaling factor for the existing contents of C1
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, N, N, 1.0, A.data(), N, B.data(), N, 0.0, C1.data(), N);

    // 📌 STEP 4: Compute product C2 = A × B manually for verification
    vector<double> C2(N * N, 0.0);
    manualMatrixMultiplication(A, B, C2, N);

    // 📌 STEP 5: Compute the difference ε = sum of absolute differences
    double difference = computeDifference(C1, C2, N);

    // 📌 STEP 6: Print results
    cout << "\nMatrix C1 (BLAS result):\n";
    printMatrix(C1, N);

    cout << "Matrix C2 (Manual result):\n";
    printMatrix(C2, N);

    cout << "\nDifference (ε) between C1 and C2:\n";
    cout << difference << "\n";

    // 📌 STEP 7: Validate correctness based on the computed difference
    if (difference < 1e-6) {
        cout << "\n✅ BLAS and manual computations match perfectly!\n";
    } else {
        cout << "\n⚠️ Warning: Significant difference found. Check your computations.\n";
    }

    return 0;
}
