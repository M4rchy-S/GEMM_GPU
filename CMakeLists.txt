cmake_minimum_required(VERSION 3.20)

# Change for your GPU's SM architecture
#set(CMAKE_CUDA_ARCHITECTURES 75)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/DetectCudaArch.cmake")

if(SAMPLE_SKIP_BUILD)
    return()
endif()

project(matrixMul LANGUAGES C CXX CUDA)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CudaSampleCommon.cmake")

find_package(CUDAToolkit REQUIRED)

include_directories(include)

add_executable(matrixMul src/matrixMul.cu)

target_compile_options(matrixMul PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

target_compile_features(matrixMul PRIVATE cxx_std_17 cuda_std_17)

target_link_libraries(matrixMul
        PRIVATE
        CUDA::cublas
)

include(InstallSamples)
setup_samples_install()
