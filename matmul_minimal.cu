#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// 最小错误检查：任何 CUDA API 出错都直接退出，便于实验时快速定位。
#define CUDA_CHECK(call)                                                        \
	do {                                                                        \
		cudaError_t err__ = (call);                                             \
		if (err__ != cudaSuccess) {                                             \
			std::cerr << "CUDA error: " << cudaGetErrorString(err__)           \
					  << " at " << __FILE__ << ":" << __LINE__ << "\n";      \
			std::exit(EXIT_FAILURE);                                            \
		}                                                                       \
	} while (0)

#define CUBLAS_CHECK(call)                                                      \
	do {                                                                        \
		cublasStatus_t status__ = (call);                                        \
		if (status__ != CUBLAS_STATUS_SUCCESS) {                                 \
			std::cerr << "cuBLAS error: " << static_cast<int>(status__)          \
					  << " at " << __FILE__ << ":" << __LINE__ << "\n";      \
			std::exit(EXIT_FAILURE);                                               \
		}                                                                         \
	} while (0)

__global__ void matmulKernelNaive(const float* A, const float* B, float* C, int N) {
	// 每个线程计算 C 中一个元素。
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;

	if (row < N && col < N) {
		float sum = 0.0f;
		for (int k = 0; k < N; ++k) {
			sum += A[row * N + k] * B[k * N + col];
		}
		C[row * N + col] = sum;
	}
}

constexpr int TILE = 16;
constexpr int OPT_BM = 64;
constexpr int OPT_BN = 64;
constexpr int OPT_BK = 8;
constexpr int OPT_TX = 32;
constexpr int OPT_TY = 8;

// 共享内存分块版本：每个 block 计算 C 的一个 TILE x TILE 子块。
__global__ void matmulKernelShared(const float* A, const float* B, float* C, int N) {
	__shared__ float tileA[TILE][TILE];
	__shared__ float tileB[TILE][TILE];

	int row = blockIdx.y * TILE + threadIdx.y;
	int col = blockIdx.x * TILE + threadIdx.x;

	float sum = 0.0f;
	const int numTiles = (N + TILE - 1) / TILE;
	for (int t = 0; t < numTiles; ++t) {
		int aCol = t * TILE + threadIdx.x;
		int bRow = t * TILE + threadIdx.y;

		tileA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
		tileB[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

		__syncthreads();
		for (int k = 0; k < TILE; ++k) {
			sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
		}
		__syncthreads();
	}

	if (row < N && col < N) {
		C[row * N + col] = sum;
	}
}

// 4070 Ti（Ada, sm_89）定向手写优化版本（合并版）：
// - 64x64 block tile + K分块8
// - 每线程2x2寄存器分块
// - shared memory 复用
// - cooperative load 使用 float4 向量化（边界时回退标量）
__global__ __launch_bounds__(OPT_TX * OPT_TY, 2)
void matmulKernelOpt4070Ti(const float* __restrict__ A,
						   const float* __restrict__ B,
						   float* __restrict__ C,
						   int N) {
	__shared__ float As[OPT_BM][OPT_BK];
	__shared__ float Bs[OPT_BK][OPT_BN];

	const int tx = threadIdx.x;
	const int ty = threadIdx.y;
	const int tid = ty * OPT_TX + tx;

	const int blockRow = blockIdx.y * OPT_BM;
	const int blockCol = blockIdx.x * OPT_BN;

	const int row0 = blockRow + ty * 2;
	const int row1 = row0 + 1;
	const int col0 = blockCol + tx * 2;
	const int col1 = col0 + 1;

	float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
	const int numTiles = (N + OPT_BK - 1) / OPT_BK;

	for (int t = 0; t < numTiles; ++t) {
		// A tile 向量化加载：64x8 = 512 个 float = 128 个 float4
		if (tid < (OPT_BM * OPT_BK) / 4) {
			int aRow = tid / (OPT_BK / 4);
			int aCol4 = (tid % (OPT_BK / 4)) * 4;
			int gRow = blockRow + aRow;
			int gCol = t * OPT_BK + aCol4;

			if (gRow < N) {
				if ((N % 4 == 0) && (gCol + 3 < N)) {
					float4 v = *reinterpret_cast<const float4*>(A + gRow * N + gCol);
					As[aRow][aCol4 + 0] = v.x;
					As[aRow][aCol4 + 1] = v.y;
					As[aRow][aCol4 + 2] = v.z;
					As[aRow][aCol4 + 3] = v.w;
				} else {
					#pragma unroll
					for (int i = 0; i < 4; ++i) {
						int gc = gCol + i;
						As[aRow][aCol4 + i] = (gc < N) ? A[gRow * N + gc] : 0.0f;
					}
				}
			} else {
				As[aRow][aCol4 + 0] = 0.0f;
				As[aRow][aCol4 + 1] = 0.0f;
				As[aRow][aCol4 + 2] = 0.0f;
				As[aRow][aCol4 + 3] = 0.0f;
			}
		}

		// B tile 向量化加载：8x64 = 512 个 float = 128 个 float4
		if (tid < (OPT_BK * OPT_BN) / 4) {
			int bRow = tid / (OPT_BN / 4);
			int bCol4 = (tid % (OPT_BN / 4)) * 4;
			int gRow = t * OPT_BK + bRow;
			int gCol = blockCol + bCol4;

			if (gRow < N) {
				if ((N % 4 == 0) && (gCol + 3 < N)) {
					float4 v = *reinterpret_cast<const float4*>(B + gRow * N + gCol);
					Bs[bRow][bCol4 + 0] = v.x;
					Bs[bRow][bCol4 + 1] = v.y;
					Bs[bRow][bCol4 + 2] = v.z;
					Bs[bRow][bCol4 + 3] = v.w;
				} else {
					#pragma unroll
					for (int i = 0; i < 4; ++i) {
						int gc = gCol + i;
						Bs[bRow][bCol4 + i] = (gc < N) ? B[gRow * N + gc] : 0.0f;
					}
				}
			} else {
				Bs[bRow][bCol4 + 0] = 0.0f;
				Bs[bRow][bCol4 + 1] = 0.0f;
				Bs[bRow][bCol4 + 2] = 0.0f;
				Bs[bRow][bCol4 + 3] = 0.0f;
			}
		}

		__syncthreads();

		#pragma unroll
		for (int k = 0; k < OPT_BK; ++k) {
			float a0 = As[ty * 2][k];
			float a1 = As[ty * 2 + 1][k];
			float b0 = Bs[k][tx * 2];
			float b1 = Bs[k][tx * 2 + 1];

			c00 += a0 * b0;
			c01 += a0 * b1;
			c10 += a1 * b0;
			c11 += a1 * b1;
		}

		__syncthreads();
	}

	if (row0 < N && col0 < N) C[row0 * N + col0] = c00;
	if (row0 < N && col1 < N) C[row0 * N + col1] = c01;
	if (row1 < N && col0 < N) C[row1 * N + col0] = c10;
	if (row1 < N && col1 < N) C[row1 * N + col1] = c11;
}

using GpuLaunchFn = void (*)(const float*, const float*, float*, int);

struct Impl {
	std::string name;
	GpuLaunchFn launch;
};

// 用一个全局 handle，main 里初始化与释放。
cublasHandle_t g_cublasHandle = nullptr;

// launcher 负责配置 grid/block，便于后续替换不同 kernel 实现。
void launchNaive(const float* d_A, const float* d_B, float* d_C, int N) {
	dim3 block(16, 16);
	dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
	matmulKernelNaive<<<grid, block>>>(d_A, d_B, d_C, N);
}

void launchShared(const float* d_A, const float* d_B, float* d_C, int N) {
	dim3 block(TILE, TILE);
	dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
	matmulKernelShared<<<grid, block>>>(d_A, d_B, d_C, N);
}

void launchOpt4070Ti(const float* d_A, const float* d_B, float* d_C, int N) {
	dim3 block(OPT_TX, OPT_TY);
	dim3 grid((N + OPT_BN - 1) / OPT_BN, (N + OPT_BM - 1) / OPT_BM);
	matmulKernelOpt4070Ti<<<grid, block>>>(d_A, d_B, d_C, N);
}

// cuBLAS 默认按列主序解释数据。
// 对于按行主序存储的 A/B，这里通过交换 A/B 的顺序获得与 naive 相同的 C = A * B 结果。
void launchCuBlas(const float* d_A, const float* d_B, float* d_C, int N) {
	const float alpha = 1.0f;
	const float beta = 0.0f;
	CUBLAS_CHECK(cublasSgemm(g_cublasHandle,
						 CUBLAS_OP_N,
						 CUBLAS_OP_N,
						 N,
						 N,
						 N,
						 &alpha,
						 d_B,
						 N,
						 d_A,
						 N,
						 &beta,
						 d_C,
						 N));
}

// 只计时 kernel 执行时间（不含 H2D/D2H 内存拷贝），返回单位为秒。
float benchmarkGpuKernelSec(const float* h_A,
						   const float* h_B,
						   int N,
						   int iters,
						   GpuLaunchFn launchFn) {
	const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

	float* d_A = nullptr;
	float* d_B = nullptr;
	float* d_C = nullptr;
	CUDA_CHECK(cudaMalloc(&d_A, bytes));
	CUDA_CHECK(cudaMalloc(&d_B, bytes));
	CUDA_CHECK(cudaMalloc(&d_C, bytes));

	CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

	// 预热一次，减少首次启动抖动（首次 launch 往往偏慢）。
	launchFn(d_A, d_B, d_C, N);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	// Event 夹住循环，先得到总毫秒，再换算成秒并取平均值。
	CUDA_CHECK(cudaEventRecord(start));
	for (int i = 0; i < iters; ++i) {
		launchFn(d_A, d_B, d_C, N);
	}
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(stop));
	CUDA_CHECK(cudaEventSynchronize(stop));

	float totalMs = 0.0f;
	CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaFree(d_A));
	CUDA_CHECK(cudaFree(d_B));
	CUDA_CHECK(cudaFree(d_C));

	return (totalMs / iters) / 1000.0f;
}

void runGpuMatmulOnce(const float* h_A,
					 const float* h_B,
					 float* h_C,
					 int N,
					 GpuLaunchFn launchFn) {
	const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

	float* d_A = nullptr;
	float* d_B = nullptr;
	float* d_C = nullptr;
	CUDA_CHECK(cudaMalloc(&d_A, bytes));
	CUDA_CHECK(cudaMalloc(&d_B, bytes));
	CUDA_CHECK(cudaMalloc(&d_C, bytes));

	CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

	launchFn(d_A, d_B, d_C, N);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

	CUDA_CHECK(cudaFree(d_A));
	CUDA_CHECK(cudaFree(d_B));
	CUDA_CHECK(cudaFree(d_C));
}

struct CheckResult {
	std::string name;
	bool pass;
	float maxAbsDiff;
};

std::vector<CheckResult> validateImplementations(const std::vector<Impl>& impls) {
	const int Ncheck = 128;
	const size_t count = static_cast<size_t>(Ncheck) * Ncheck;

	std::vector<float> A(count), B(count), C_ref(count), C_out(count);
	for (size_t i = 0; i < count; ++i) {
		A[i] = 1.0f + static_cast<float>(i % 7);
		B[i] = 0.5f + static_cast<float>(i % 11);
	}

	runGpuMatmulOnce(A.data(), B.data(), C_ref.data(), Ncheck, launchNaive);
	std::vector<CheckResult> results;
	results.reserve(impls.size());

	for (const auto& impl : impls) {
		runGpuMatmulOnce(A.data(), B.data(), C_out.data(), Ncheck, impl.launch);

		float maxAbsDiff = 0.0f;
		for (size_t i = 0; i < count; ++i) {
			float diff = std::fabs(C_out[i] - C_ref[i]);
			if (diff > maxAbsDiff) {
				maxAbsDiff = diff;
			}
		}

		bool ok = (maxAbsDiff < 1e-2f);
		results.push_back({impl.name, ok, maxAbsDiff});
		std::cout << "check(" << impl.name << "): " << (ok ? "PASS" : "FAIL")
				  << " (max_abs_diff=" << maxAbsDiff << ")\n";
	}

	return results;
}

CheckResult findCheckResult(const std::vector<CheckResult>& checks, const std::string& name) {
	for (const auto& check : checks) {
		if (check.name == name) {
			return check;
		}
	}
	return {name, false, -1.0f};
}

int main() {
	// N: 矩阵边长；iters: 计时迭代次数（越大越平滑，但总耗时越长）。
	const int N = 10000;
	const int iters = 10;
	const size_t count = static_cast<size_t>(N) * N;

	std::vector<float> A(count), B(count);
	for (size_t i = 0; i < count; ++i) {
		A[i] = 1.0f + static_cast<float>(i % 7);
		B[i] = 0.5f + static_cast<float>(i % 11);
	}

	CUBLAS_CHECK(cublasCreate(&g_cublasHandle));

	// 在这里追加实现即可做横向对比（例如 tiled / wmma）。
	std::vector<Impl> impls = {
		{"naive", launchNaive},
		{"shared", launchShared},
		{"opt_4070ti", launchOpt4070Ti},
		{"cublas", launchCuBlas},
	};

	// 简单结果校验：小尺寸比对，不影响主计时口径。
	std::vector<CheckResult> checks = validateImplementations(impls);

	bool needHeader = true;
	{
		std::ifstream existing("matmul_results.csv");
		needHeader = !existing.good() || (existing.peek() == std::ifstream::traits_type::eof());
	}

	std::ofstream csv("matmul_results.csv", std::ios::app);
	if (!csv.is_open()) {
		std::cerr << "[WARN] failed to open matmul_results.csv for writing\n";
	} else if (needHeader) {
		csv << "impl,N,iters,avg_kernel_s,check_pass,max_abs_diff\n";
	}

	for (const auto& impl : impls) {
		float gpuSec = benchmarkGpuKernelSec(A.data(), B.data(), N, iters, impl.launch);
		std::cout << "GPU(" << impl.name << ") avg kernel: " << gpuSec << " s\n";

		if (csv.is_open()) {
			CheckResult check = findCheckResult(checks, impl.name);
			csv << impl.name << ","
				<< N << ","
				<< iters << ","
				<< gpuSec << ","
				<< (check.pass ? "PASS" : "FAIL") << ","
				<< check.maxAbsDiff << "\n";
		}
	}

	if (csv.is_open()) {
		csv.close();
		std::cout << "CSV written: matmul_results.csv\n";
	}

	CUBLAS_CHECK(cublasDestroy(g_cublasHandle));
 	g_cublasHandle = nullptr;

	return 0;
}
  