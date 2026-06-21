#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <random>
#include <cmath>
#include "gemm.hpp"
#include "timer.hpp"

static void fill_rand(float* M, int N, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < N * N; i++)
        M[i] = dist(rng);
}

static bool results_match(const float* ref, const float* out, int N) {
    for (int i = 0; i < N * N; i++) {
        float diff  = std::fabs(ref[i] - out[i]);
        float scale = std::max(1.0f, std::fabs(ref[i]));
        if (diff / scale > 1e-2f)
            return false;
    }
    return true;
}

static std::string fmtms(double ms) {
    if (ms < 0) return "  N/A  ";
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2) << ms;
    return ss.str();
}

int main() {
    const int sizes[] = {256, 512, 1024, 2048, 4096};

    constexpr int W   = 14;
    const std::string sep(8 + W * 3, '-');

    std::cout << "\n  GEMM Benchmark  -  CUDA vs OpenCL vs OpenMP (fp32)\n";
    std::cout << "  " << sep << "\n";
    std::cout << "  " << std::left
              << std::setw(8) << "Size"
              << std::setw(W) << "CUDA (ms)"
              << std::setw(W) << "OpenCL (ms)"
              << std::setw(W) << "OpenMP (ms)" << "\n";
    std::cout << "  " << sep << "\n";

    for (int N : sizes) {
        size_t elems = (size_t)N * N;
        std::vector<float> A(elems), B(elems);
        std::vector<float> Cc(elems), Co(elems), Cm(elems);

        fill_rand(A.data(), N, 42);
        fill_rand(B.data(), N, 137);

        double ms_cuda = -1.0, ms_ocl = -1.0;

        try {
            ms_cuda = gemm_cuda(A.data(), B.data(), Cc.data(), N);
        } catch (const std::exception& e) {
            std::cerr << "  [CUDA]   " << e.what() << "\n";
        }

        try {
            ms_ocl = gemm_opencl(A.data(), B.data(), Co.data(), N);
        } catch (const std::exception& e) {
            std::cerr << "  [OpenCL] " << e.what() << "\n";
        }

        Timer t;
        t.start();
        gemm_cpu(A.data(), B.data(), Cm.data(), N);
        double ms_omp = t.stop();

        // Correctness check — only for smaller sizes to avoid the wait
        if (N <= 512) {
            if (ms_cuda > 0 && !results_match(Cm.data(), Cc.data(), N))
                std::cerr << "  [!] CUDA result mismatch at N=" << N << "\n";
            if (ms_ocl > 0 && !results_match(Cm.data(), Co.data(), N))
                std::cerr << "  [!] OpenCL result mismatch at N=" << N << "\n";
        }

        std::string label = std::to_string(N) + "x" + std::to_string(N);
        std::cout << "  " << std::left
                  << std::setw(8) << label
                  << std::setw(W) << fmtms(ms_cuda)
                  << std::setw(W) << fmtms(ms_ocl)
                  << std::setw(W) << fmtms(ms_omp)
                  << "\n";
    }

    std::cout << "  " << sep << "\n\n";
    return 0;
}
