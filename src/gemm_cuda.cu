#include "gemm.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>

#define TILE 32

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                               \
        if (_e != cudaSuccess) {                                             \
            char _buf[256];                                                  \
            snprintf(_buf, sizeof(_buf), "CUDA %s — %s",                    \
                     cudaGetErrorName(_e), cudaGetErrorString(_e));          \
            throw std::runtime_error(_buf);                                  \
        }                                                                    \
    } while (0)

// Each thread block loads a TILE×TILE sub-matrix of A and B into shared
// memory, computes partial dot products, then advances to the next tile.
// Shared memory reduces global memory reads by a factor of TILE.
__global__ void sgemm_tiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    int tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < tiles; t++) {
        int ac = t * TILE + threadIdx.x;
        int br = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < N && ac < N) ? A[row * N + ac]  : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (br  < N && col < N) ? B[br  * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }

    if (row < N && col < N)
        C[row * N + col] = sum;
}

double gemm_cuda(const float* A, const float* B, float* C, int N) {
    size_t bytes = (size_t)N * N * sizeof(float);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    cudaEventRecord(e0);
    sgemm_tiled<<<grid, block>>>(dA, dB, dC, N);
    cudaEventRecord(e1);
    CUDA_CHECK(cudaEventSynchronize(e1));

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);

    CUDA_CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    return ms;
}
