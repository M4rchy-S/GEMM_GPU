#include <assert.h>
#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cublas_v2.h>

#define TILE_SIZE 16
#define REPEATS 20

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA error: "                       \
                      << cudaGetErrorString(err) << std::endl; \
            return 1;                                         \
        }                                                     \
    } while (0)


// ============================================================
// Kernel 1: Global Memory
// ============================================================

__global__ void matmul_thread(
		const float *A,
		const float *B,
		float *C,
		int n
		) {
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;

	if (row < n && col < n) {
		float sum = 0.0f;

		for (int k = 0; k < n; ++k) {
			sum += A[row * n + k] * B[k * n + col];
		}

		C[row * n + col] = sum;
	}
}


// ============================================================
// Kernel 2: Shared Memory
// ============================================================

__global__ void matmul_shared(
		const float *A,
		const float *B,
		float *C,
		const int n
		) {
	__shared__ float tile_A[TILE_SIZE][TILE_SIZE];
	__shared__ float tile_B[TILE_SIZE][TILE_SIZE];

	int row = blockIdx.y * TILE_SIZE + threadIdx.y;
	int col = blockIdx.x * TILE_SIZE + threadIdx.x;

	float sum = 0.0f;

	int num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;

	for (int tile = 0; tile < num_tiles; ++tile) {
		int a_col = tile * TILE_SIZE + threadIdx.x;
		int b_row = tile * TILE_SIZE + threadIdx.y;

		if (row < n && a_col < n) {
			tile_A[threadIdx.y][threadIdx.x] =
					A[row * n + a_col];
		} else {
			tile_A[threadIdx.y][threadIdx.x] = 0.0f;
		}

		if (b_row < n && col < n) {
			tile_B[threadIdx.y][threadIdx.x] =
					B[b_row * n + col];
		} else {
			tile_B[threadIdx.y][threadIdx.x] = 0.0f;
		}

		__syncthreads();

		for (int k = 0; k < TILE_SIZE; ++k) {
			sum += tile_A[threadIdx.y][k] *
					tile_B[k][threadIdx.x];
		}

		__syncthreads();
	}

	if (row < n && col < n) {
		C[row * n + col] = sum;
	}
}

cublasStatus_t matmul_cublas(
		cublasHandle_t handle,
		const float *A,
		const float *B,
		float *C,
		const int n
		) {
	const float alpha = 1.0f;
	const float beta = 0.0f;

	return cublasSgemm(
			handle,
			CUBLAS_OP_N,
			CUBLAS_OP_N,
			n, n, n,
			&alpha,
			B, n,
			A, n,
			&beta,
			C, n
			);
}


// ============================================================
// CPU reference implementation
// ============================================================

void matmul_cpu(
		const std::vector<float> &A,
		const std::vector<float> &B,
		std::vector<float> &C,
		const int n
		) {
	for (int row = 0; row < n; ++row) {
		for (int col = 0; col < n; ++col) {
			float sum = 0.0f;

			for (int k = 0; k < n; ++k) {
				sum += A[row * n + k] * B[k * n + col];
			}

			C[row * n + col] = sum;
		}
	}
}

// ============================================================
// GFLOPS calculation function
// ============================================================

double ms_to_gflops(const float time_ms, const int n_size) {
	return (2.0f * n_size * n_size * n_size) / (time_ms * 1000000.0f);
}


// ============================================================
// Result validation
// ============================================================

bool check_results(
		const std::vector<float> &reference,
		const std::vector<float> &result
		) {
	for (size_t i = 0; i < reference.size(); ++i) {
		float diff = std::fabs(reference[i] - result[i]);

		if (diff > 1e-2f) {
			return false;
		}
	}

	return true;
}


// ============================================================
// Benchmark
// ============================================================

int main() {
	const int sizes[] = { 256, 512, 1024, 2048 };

	std::cout << std::fixed << std::setprecision(4);

	std::cout << "Matrix Multiplication Benchmark\n";
	std::cout << "Tile size: " << TILE_SIZE << "x" << TILE_SIZE << "\n\n";

	cublasHandle_t cublas_handle;

	if (cublasCreate(&cublas_handle) != CUBLAS_STATUS_SUCCESS) {
		std::cerr << "cuBLAS initialization failed\n";
		return 1;
	}

	for (const int n : sizes) {
		std::cout << "====================================\n";
		std::cout << "Matrix size: " << n << "x" << n << "\n";

		const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);

		std::vector<float> h_A(n * n);
		std::vector<float> h_B(n * n);
		std::vector<float> h_C(n * n);
		std::vector<float> h_reference(n * n);

		for (int i = 0; i < n * n; ++i) {
			h_A[i] = 1.0f / (i % 100 + 1);
			h_B[i] = 1.0f / (i % 100 + 1);
		}

		// CPU reference
		matmul_cpu(h_A, h_B, h_reference, n);

		float *d_A, *d_B, *d_C;

		CUDA_CHECK(cudaMalloc(&d_A, bytes));
		CUDA_CHECK(cudaMalloc(&d_B, bytes));
		CUDA_CHECK(cudaMalloc(&d_C, bytes));

		CUDA_CHECK(cudaMemcpy(
			d_A, h_A.data(), bytes, cudaMemcpyHostToDevice
		));

		CUDA_CHECK(cudaMemcpy(
			d_B, h_B.data(), bytes, cudaMemcpyHostToDevice
		));

		dim3 threads(TILE_SIZE, TILE_SIZE);
		dim3 blocks(
				(n + TILE_SIZE - 1) / TILE_SIZE,
				(n + TILE_SIZE - 1) / TILE_SIZE
				);

		cudaEvent_t start, stop;

		CUDA_CHECK(cudaEventCreate(&start));
		CUDA_CHECK(cudaEventCreate(&stop));

		// ----------------------------------------------------
		// Kernel 1: matmul_thread
		// ----------------------------------------------------

		matmul_thread<<<blocks, threads>>>(d_A, d_B, d_C, n);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());

		CUDA_CHECK(cudaEventRecord(start));

		for (int i = 0; i < REPEATS; ++i) {
			matmul_thread<<<blocks, threads>>>(d_A, d_B, d_C, n);
		}

		CUDA_CHECK(cudaEventRecord(stop));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float time_thread = 0.0f;

		CUDA_CHECK(cudaEventElapsedTime(
			&time_thread, start, stop
		));

		time_thread /= REPEATS;

		CUDA_CHECK(cudaMemcpy(
			h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost
		));

		assert(check_results(h_reference, h_C));

		// ----------------------------------------------------
		// Kernel 2: matmul_shared
		// ----------------------------------------------------

		matmul_shared<<<blocks, threads>>>(d_A, d_B, d_C, n);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());

		CUDA_CHECK(cudaEventRecord(start));

		for (int i = 0; i < REPEATS; ++i) {
			matmul_shared<<<blocks, threads>>>(d_A, d_B, d_C, n);
		}

		CUDA_CHECK(cudaEventRecord(stop));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float time_shared = 0.0f;

		CUDA_CHECK(cudaEventElapsedTime(
			&time_shared, start, stop
		));

		time_shared /= REPEATS;

		CUDA_CHECK(cudaMemcpy(
			h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost
		));

		assert(check_results(h_reference, h_C));

		// ----------------------------------------------------
		// Kernel 3: cuBLAS
		// ----------------------------------------------------

		// Warm-up
		if (matmul_cublas(cublas_handle, d_A, d_B, d_C, n)
			!= CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cuBLAS GEMM failed\n";
			return 1;
		}

		CUDA_CHECK(cudaDeviceSynchronize());

		CUDA_CHECK(cudaEventRecord(start));

		for (int i = 0; i < REPEATS; ++i) {
			if (matmul_cublas(cublas_handle, d_A, d_B, d_C, n)
				!= CUBLAS_STATUS_SUCCESS) {
				std::cerr << "cuBLAS GEMM failed\n";
				return 1;
			}
		}

		CUDA_CHECK(cudaEventRecord(stop));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float time_cublas = 0.0f;

		CUDA_CHECK(cudaEventElapsedTime(
			&time_cublas, start, stop
		));

		time_cublas /= REPEATS;

		CUDA_CHECK(cudaMemcpy(
			h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost
		));

		assert(check_results(h_reference, h_C));

		// ----------------------------------------------------
		// Results
		// ----------------------------------------------------

		std::cout << "matmul_thread:\n";
		std::cout << "  Average time: " << time_thread << " ms\n";
		std::cout << "  GFLOPS: " <<  ms_to_gflops(time_thread, n) << " \n";

		std::cout << "matmul_shared:\n";
		std::cout << "  Average time: " << time_shared << " ms\n";
		std::cout << "  GFLOPS: " <<  ms_to_gflops(time_shared, n) << " \n";

		std::cout << "matmul_cublas:\n";
		std::cout << "  Average time: " << time_cublas << " ms\n";
		std::cout << "  GFLOPS: " <<  ms_to_gflops(time_cublas, n) << " \n";

		std::cout << "Speedup vs thread: " << time_thread / time_cublas << "x\n";

		std::cout << "Speedup vs shared: " << time_shared / time_cublas << "x\n";

		CUDA_CHECK(cudaEventDestroy(start));
		CUDA_CHECK(cudaEventDestroy(stop));

		CUDA_CHECK(cudaFree(d_A));
		CUDA_CHECK(cudaFree(d_B));
		CUDA_CHECK(cudaFree(d_C));

		std::cout << std::endl;
	}

	cublasDestroy(cublas_handle);

	return 0;
}