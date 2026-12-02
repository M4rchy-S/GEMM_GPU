# GEMM Benchmark on CUDA

## Description

This is repository was created for research and course paper about General Matrix Multiplication on GPU using CUDA kernels and libraries by Nvidia.

Tests built in Benchmark:
1. Naive thread approach
2. Block level with Shared Memory
3. cuBLAS method for GEMM

## Parameters tuning

Parameters that can be changed in source code:
1. TILE_SIZE - tile size block on Tile[size][size]
2. REPEATS - repeats for each test
3. sizes[] - large matrix sizes for Floating point evaluation results in Matrix[size][size] format

## Running project (Windows)

### Prerequirements
1. NVidia GPU with CUDA kernels
2. [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
2. Visual Studio 2019 version 16.5 or later
3. CMake (version 3.20 or later)

### Compiling in terminal 
1. Go to downloaded repository and create a build directory:

```sh
mkdir build && cd build
```

2. Configure the project CMake

```sh
cmake .. -DCMAKE_CUDA_ARCHITECTURES=[arch]
```

Replace [arch] with your GPU's SM version (e.g. 90 for sm_90)


3. To build project in terminal
```sh
cmake --build . --config Release
```


### Build with IDE (Visual Studio)
1. Go to downloaded repository and create a build directory:

```sh
mkdir build && cd build
```

2. Configure the project CMake

```sh
cmake .. -DCMAKE_CUDA_ARCHITECTURES=[arch]
```

3. Open solution with Visual Studio

### Build with IDE (Clion)
1. Go to downloaded repository and edit CMake configuration file with your architecture

2. Open Clion and build cmake
3. Run and debug project


## Supported SM Architectures

[SM 5.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 5.2 ](https://developer.nvidia.com/cuda-gpus)  [SM 5.3 ](https://developer.nvidia.com/cuda-gpus)  [SM 6.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 6.1 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.2 ](https://developer.nvidia.com/cuda-gpus)  [SM 7.5 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.0 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.6 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.7 ](https://developer.nvidia.com/cuda-gpus)  [SM 8.9 ](https://developer.nvidia.com/cuda-gpus)  [SM 9.0 ](https://developer.nvidia.com/cuda-gpus)

## Supported OSes

Windows

## Supported CPU Architecture

x86_64

## CUDA APIs involved

### [CUDA Runtime API](http://docs.nvidia.com/cuda/cuda-runtime-api/index.html)
cudaStreamCreateWithFlags, cudaProfilerStop, cudaMalloc, cudaFree, cudaMallocHost, cudaProfilerStart, cudaEventSynchronize, cudaEventRecord, cudaFreeHost, cudaStreamSynchronize, cudaEventDestroy, cudaEventElapsedTime, cudaMemcpyAsync, cudaEventCreate


## References (for more details)

[CUDA code Samples](https://github.com/NVIDIA/cuda-samples)
