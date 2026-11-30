# CUDA GEMM benchmark: naive, shared-memory tiled, cuBLAS


## Scope
This project compares:
- `naive`: each thread computes one output element, reading operands directly from global memory.
- `tiled`: block-level tiles staged into shared memory; tile sizes 8, 16, and 32.
- `cublas`: FP32 `cublasSgemm` reference library implementation.

Matrix sizes: 256, 512, 1024, 2048. Each configuration runs 5 warmups and 30 timed repetitions. The program reports median kernel time and effective GFLOP/s, and writes a CSV summary row per configuration. This is a starting harness; profiler-derived hardware metrics are intentionally collected separately.

## Build
Requires an NVIDIA GPU, CUDA Toolkit, cuBLAS, and CMake.\n```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run
```bash
./build/gemm_benchmark results/raw/benchmark.csv
# or
./scripts/run_benchmarks.sh
```

CSV fields: `implementation,N,tile_size,run_id,time_ms,gflops`. Note: `run_id=0` because the CSV records the median of the repetitions for each configuration. The console reports correctness error versus cuBLAS reference. This first version uses a tolerance warning rather than aborting; inspect warnings.


## Profiling with Nsight Compute
Run profiling separately from timing campaigns because profiler overhead affects measurements. Example:
```bash
ncu --set full ./build/gemm_benchmark results/raw/profile.csv
```
Depending on your GPU and Nsight Compute version, the full metric set may be very large and some metrics may be unsupported. For a focused report, select relevant metrics in Nsight Compute UI/CLI, such as achieved occupancy, shared-memory bank conflicts, and global-memory throughput. Consult `ncu --query-metrics` on your machine for supported metric names.


## Notes and limitations
- All kernels use FP32. cuBLAS may choose a different internal algorithm; numerical results can differ slightly.
- The benchmark uses square matrices and a deterministic input seed.
- CUDA Events measure GPU execution between event records, excluding host-side allocation/initialization.
- For a stronger study, keep raw repetitions, report median and spread, and rerun campaigns under stable GPU conditions. The current program stores per-configuration medians only.
- Hardware metrics are not captured in the CSV by this runner.
