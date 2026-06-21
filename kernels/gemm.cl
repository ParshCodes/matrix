// Tiled GEMM kernel — tile size is set at build time via -DTILE=<N>
#ifndef TILE
#define TILE 16
#endif

__kernel void sgemm_tiled(__global const float* A,
                          __global const float* B,
                          __global float* C,
                          int N)
{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    int row = get_global_id(1);
    int col = get_global_id(0);
    int lr  = get_local_id(1);
    int lc  = get_local_id(0);

    float sum   = 0.0f;
    int   tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < tiles; t++) {
        int ac = t * TILE + lc;
        int br = t * TILE + lr;

        As[lr][lc] = (row < N && ac < N) ? A[row * N + ac]  : 0.0f;
        Bs[lr][lc] = (br  < N && col < N) ? B[br  * N + col] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE; k++)
            sum += As[lr][k] * Bs[k][lc];

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < N && col < N)
        C[row * N + col] = sum;
}
