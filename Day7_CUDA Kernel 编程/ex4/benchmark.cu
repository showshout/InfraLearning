// Day 7 / 实验 4：改变 Block Size 测试性能（Vector Add + Reduce Sum）
//
// 编译：
//   nvcc -O3 benchmark.cu -o benchmark
// 运行：
//   ./benchmark              # 输出全部测试的 Markdown 表格
//   ./benchmark --csv        # 输出 CSV，便于自己画图
//
// 做法：
//   固定 N，测试 Block Size = 64, 128, 256, 512, 1024。
//   每个配置先 warmup，再重复 5 轮、每轮用 CUDA Event 测 100 次 Kernel，
//   取 5 轮平均时间的中位数，减少共享机器上的噪声影响。

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace std;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            cerr << "CUDA Error: " << cudaGetErrorString(err__)               \
                 << " (" << #call << ") at " << __FILE__ << ":" << __LINE__   \
                 << endl;                                                     \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------- Kernel 1: Vector Add ----------------
__global__ void vector_add(const float* A, const float* B, float* C, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = A[idx] + B[idx];
    }
}

// ---------------- Kernel 2: Reduce Sum（同 ex2） ----------------
__global__ void reduce_sum_kernel(const float* input, float* output, int n) {
    __shared__ float shared[1024];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        sum += input[i];
    }
    shared[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}

// 用 CUDA Event 测一次多次连续 Launch 的平均时间（ms）
template <typename LaunchFn>
float measure_avg_ms(LaunchFn launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

// 重复 trials 轮，取中位数
template <typename LaunchFn>
float measure_median_ms(LaunchFn launch, int warmup, int iters, int trials) {
    vector<float> samples;
    for (int t = 0; t < trials; ++t) {
        samples.push_back(measure_avg_ms(launch, warmup, iters));
    }
    sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Row {
    const char* kernel;
    int n;
    int threads;
    int blocks;
    float ms;
    double gbps;
};

int main(int argc, char** argv) {
    const bool csv = argc > 1 && strcmp(argv[1], "--csv") == 0;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    cerr << "GPU: " << prop.name << '\n';

    const vector<int> sizes = {1024, 65536, 1048576, 16777216};
    const vector<int> block_sizes = {64, 128, 256, 512, 1024};

    vector<Row> rows;

    for (int n : sizes) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);

        // 准备输入数据（值本身不影响访存为主的性能测试）
        vector<float> h_A(n), h_B(n);
        for (int i = 0; i < n; ++i) {
            h_A[i] = (i % 17) * 0.25f - 2.0f;
            h_B[i] = (i % 13) * 0.5f + 1.0f;
        }

        float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        float *d_block_sums = nullptr, *d_result = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));
        CUDA_CHECK(cudaMalloc(&d_block_sums, 1024 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_result, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

        // 小规模 Kernel 执行时间短，多迭代几次让 Event 计时更稳定
        const int iters = (n <= 65536) ? 200 : 100;
        const int warmup = 20;
        const int trials = 5;

        // -------- Vector Add --------
        for (int threads : block_sizes) {
            if (threads > prop.maxThreadsPerBlock) continue;
            const int blocks = 1 + (n - 1) / threads;
            auto launch = [&]() {
                vector_add<<<blocks, threads>>>(d_A, d_B, d_C, n);
                CUDA_CHECK(cudaGetLastError());
            };
            const float ms = measure_median_ms(launch, warmup, iters, trials);
            // 每个元素读 A、B 写 C：12 字节
            const double gbps = (3.0 * bytes) / (ms * 1e-3) / 1e9;
            rows.push_back({"vector_add", n, threads, blocks, ms, gbps});
        }

        // -------- Reduce Sum（两阶段） --------
        for (int threads : block_sizes) {
            if (threads > prop.maxThreadsPerBlock) continue;
            const int blocks_1 = min(1024, 1 + (n - 1) / threads);
            auto launch = [&]() {
                reduce_sum_kernel<<<blocks_1, threads>>>(d_A, d_block_sums, n);
                CUDA_CHECK(cudaGetLastError());
                reduce_sum_kernel<<<1, threads>>>(d_block_sums, d_result, blocks_1);
                CUDA_CHECK(cudaGetLastError());
            };
            const float ms = measure_median_ms(launch, warmup, iters, trials);
            // Reduce 只读一遍输入：4 字节/元素
            const double gbps = static_cast<double>(bytes) / (ms * 1e-3) / 1e9;
            rows.push_back({"reduce_sum", n, threads, blocks_1, ms, gbps});
        }

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_block_sums));
        CUDA_CHECK(cudaFree(d_result));
    }

    // ---------------- 输出结果 ----------------
    if (csv) {
        cout << "kernel,N,block_size,grid_size,avg_ms,bandwidth_gbs\n";
        for (const Row& r : rows) {
            cout << r.kernel << "," << r.n << "," << r.threads << ","
                 << r.blocks << "," << fixed << setprecision(6) << r.ms << ","
                 << setprecision(2) << r.gbps << "\n";
        }
    } else {
        const char* cur = nullptr;
        for (const Row& r : rows) {
            if (cur != r.kernel) {
                cur = r.kernel;
                cout << "\n### " << cur << "\n\n";
                cout << "| N | Block Size | Grid Size | Avg Kernel Time (ms) | Effective Bandwidth (GB/s) |\n";
                cout << "|---:|---:|---:|---:|---:|\n";
            }
            cout << "| " << r.n << " | " << r.threads << " | " << r.blocks
                 << " | " << fixed << setprecision(6) << r.ms << " | "
                 << setprecision(2) << r.gbps << " |\n";
        }
    }
    return 0;
}
