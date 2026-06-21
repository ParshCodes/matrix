#pragma once

// Returns kernel execution time in milliseconds.
void   gemm_cpu    (const float* A, const float* B, float* C, int N);
double gemm_cuda   (const float* A, const float* B, float* C, int N);
double gemm_opencl (const float* A, const float* B, float* C, int N);
