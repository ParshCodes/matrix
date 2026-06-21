#include "gemm.hpp"
#include <CL/cl.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <stdexcept>

#ifndef KERNEL_DIR
#define KERNEL_DIR "kernels/"
#endif

static std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error(std::string("Cannot open kernel file: ") + path);
    return std::string(std::istreambuf_iterator<char>(f),
                       std::istreambuf_iterator<char>());
}

static cl_device_id pick_gpu() {
    cl_uint np = 0;
    clGetPlatformIDs(0, nullptr, &np);
    if (np == 0) throw std::runtime_error("No OpenCL platforms found");

    std::vector<cl_platform_id> platforms(np);
    clGetPlatformIDs(np, platforms.data(), nullptr);

    for (auto& p : platforms) {
        cl_device_id dev;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) == CL_SUCCESS)
            return dev;
    }
    throw std::runtime_error("No OpenCL GPU device found");
}

double gemm_opencl(const float* A, const float* B, float* C, int N) {
    cl_int err;
    cl_device_id dev = pick_gpu();
    cl_context ctx   = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);

    cl_queue_properties props[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, dev, props, &err);

    std::string src  = read_file(KERNEL_DIR "gemm.cl");
    const char* cstr = src.c_str();
    cl_program prog  = clCreateProgramWithSource(ctx, 1, &cstr, nullptr, &err);

    if (clBuildProgram(prog, 1, &dev, "-DTILE=16", nullptr, nullptr) != CL_SUCCESS) {
        size_t logLen = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logLen);
        std::string log(logLen, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, logLen, log.data(), nullptr);
        clReleaseProgram(prog);
        clReleaseCommandQueue(queue);
        clReleaseContext(ctx);
        throw std::runtime_error("OpenCL build error:\n" + log);
    }

    cl_kernel kernel = clCreateKernel(prog, "sgemm_tiled", &err);

    size_t bytes = (size_t)N * N * sizeof(float);
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR, bytes, (void*)A, &err);
    cl_mem dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR, bytes, (void*)B, &err);
    cl_mem dC = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &dA);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &dB);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &dC);
    clSetKernelArg(kernel, 3, sizeof(int),    &N);

    const size_t TILE = 16;
    size_t global[2] = {(size_t)((N + TILE - 1) / TILE * TILE),
                        (size_t)((N + TILE - 1) / TILE * TILE)};
    size_t local[2]  = {TILE, TILE};

    cl_event ev;
    clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, &ev);
    clFinish(queue);

    cl_ulong t0, t1;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);

    clEnqueueReadBuffer(queue, dC, CL_TRUE, 0, bytes, C, 0, nullptr, nullptr);

    clReleaseEvent(ev);
    clReleaseMemObject(dA);
    clReleaseMemObject(dB);
    clReleaseMemObject(dC);
    clReleaseKernel(kernel);
    clReleaseProgram(prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);

    return (t1 - t0) * 1e-6;   // ns -> ms
}
