cmake_minimum_required(VERSION 3.18)
project(gemm_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP     REQUIRED)
find_package(OpenCL     REQUIRED)

add_executable(gemm_bench
    src/main.cpp
    src/gemm_cpu.cpp
    src/gemm_opencl.cpp
    src/gemm_cuda.cu
)

target_include_directories(gemm_bench PRIVATE include)

# Embed the kernel directory at compile time so the binary can always find gemm.cl
target_compile_definitions(gemm_bench PRIVATE
    KERNEL_DIR="${CMAKE_SOURCE_DIR}/kernels/"
)

# GPU architectures — covers Volta through Ada Lovelace; add yours if needed
set_target_properties(gemm_bench PROPERTIES
    CUDA_ARCHITECTURES "70;75;86;89"
)

if(MSVC)
    target_compile_options(gemm_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX2>
    )
else()
    target_compile_options(gemm_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
endif()

target_link_libraries(gemm_bench PRIVATE
    CUDA::cudart
    OpenMP::OpenMP_CXX
    OpenCL::OpenCL
)
