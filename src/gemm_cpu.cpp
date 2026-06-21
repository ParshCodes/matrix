#include "gemm.hpp"
#include <omp.h>
#include <cstring>

// Cache-friendly ikj loop order: inner loop strides through B row-major,
// outer k loop hoists the A element so it's loaded once per row.
void gemm_cpu(const float* A, const float* B, float* C, int N) {
    memset(C, 0, (size_t)N * N * sizeof(float));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < N; k++) {
            float a = A[i * N + k];
            for (int j = 0; j < N; j++)
                C[i * N + j] += a * B[k * N + j];
        }
    }
}
