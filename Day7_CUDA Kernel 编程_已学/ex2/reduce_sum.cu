// Day 7 / 实验 2：CUDA 实现简单 Reduce Sum —— sum = A[0] + A[1] + ... + A[N-1]
//
// 编译：
//   nvcc -O3 reduce_sum.cu -o reduce_sum
// 运行：
//   ./reduce_sum                    # N=1048576, threads=256
//   ./reduce_sum 1000 256           # 指定 N 和 Block Size（需为 2 的幂）
//
// 思路（两阶段 / two-pass）：
//   阶段 1：用 blocks 个 Block 把数组切成若干段，每个 Block 内部用 Shared Memory
//           做树形归约，把自己负责的那段的和写到 d_block_sums[blockIdx.x]。
//   阶段 2：只有一个 Block，把 d_block_sums 里的 blocks 个数再归约成最终结果。
// 两阶段都是确定性的（相加顺序固定），且比每个 Block 都 atomicAdd 更容易理解、
// 在大数组下也更少原子竞争。

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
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

// ---------------------------------------------------------------
// 归约 Kernel：每个 Block 把自己分摊到的元素求和，写到 output[blockIdx.x]。
//
// 和普通 Vector Add 不同，这里的结果要「合并」：几百个线程的部分和最终要加到一起，
// 所以需要 Block 内协作（Shared Memory + __syncthreads）。
//
// 要求：blockDim.x 是 2 的幂且 <= 1024（树形归约按 1/2 折半）。
// ---------------------------------------------------------------
__global__ void reduce_sum_kernel(const float* input, float* output, int n) {
    // 每个 Block 最多 1024 个线程，这块 Shared Memory 只在本 Block 内可见。
    __shared__ float shared[1024];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.x;  // 整个 Grid 的线程总数

    // 1. 每个线程用 Grid-Stride Loop 累加自己负责的元素，得到局部和。
    //    同一轮里相邻线程访问相邻地址，访存是合并的。
    float sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        sum += input[i];
    }

    // 2. 把每个线程的局部和写进 Shared Memory。
    shared[tid] = sum;
    __syncthreads();  // 等 Block 内所有线程都写完，才能开始读别人的

    // 3. 树形归约：步长依次为 blockDim/2, blockDim/4, ..., 1。
    //    s = blockDim/2 时，线程 0 加线程 128，线程 1 加 129 ...；
    //    下一轮步长减半，最终 shared[0] 就是整个 Block 的总和。
    //    每轮之间必须 __syncthreads()，否则下一轮会读到还没写完的值。
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // 4. 每个 Block 只让 0 号线程写出一个结果。
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}

// 和 ex1 相同，用确定的规律生成输入，方便 PyTorch 复现。
static void init_input(int n, vector<float>& A) {
    A.resize(n);
    for (int i = 0; i < n; ++i) {
        A[i] = (i % 17) * 0.25f - 2.0f;
    }
}

int main(int argc, char** argv) {
    int n = 1 << 20;     // 默认 N = 1,048,576
    int threads = 256;   // 默认每个 Block 256 个 Thread
    if (argc >= 2) n = atoi(argv[1]);
    if (argc >= 3) threads = atoi(argv[2]);

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    // 树形归约要求 blockDim 是 2 的幂；另外不能超过设备限制
    const bool power_of_two = threads > 0 && (threads & (threads - 1)) == 0;
    if (n <= 0 || !power_of_two || threads > prop.maxThreadsPerBlock ||
        threads > 1024) {
        cerr << "Invalid N (" << n << ") or block size (" << threads
             << ", must be a power of 2 and <= " << min(1024, prop.maxThreadsPerBlock)
             << ")\n";
        return 1;
    }

    // 阶段 1 的 Block 数：最多 1024 个（够打满 SM 且阶段 2 也能轻松处理），
    // 同时不超过「每个 Block 至少分到一个线程所需」的数量。
    const int blocks = min(1024, 1 + (n - 1) / threads);
    if (blocks > prop.maxGridSize[0]) {
        cerr << "Grid too large\n";
        return 1;
    }

    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t block_sum_bytes = static_cast<size_t>(blocks) * sizeof(float);

    // ---------------- Host 准备数据 ----------------
    vector<float> h_A;
    init_input(n, h_A);

    // ---------------- Device 申请显存 ----------------
    float* d_A = nullptr;
    float* d_block_sums = nullptr;
    float* d_result = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_block_sums, block_sum_bytes));
    CUDA_CHECK(cudaMalloc(&d_result, sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));

    cout << "GPU: " << prop.name << '\n'
         << "N: " << n << '\n'
         << "Threads per Block: " << threads << '\n'
         << "Blocks (stage 1): " << blocks << '\n';

    // 一次完整的 Reduce = 阶段 1 + 阶段 2 两次 Kernel Launch
    auto launch = [&]() {
        // 阶段 1：blocks 个 Block，结果写到 d_block_sums[0..blocks-1]
        reduce_sum_kernel<<<blocks, threads>>>(d_A, d_block_sums, n);
        CUDA_CHECK(cudaGetLastError());

        // 阶段 2：只用 1 个 Block，把 blocks 个部分和再归约一次。
        // 这里复用了同一个 Kernel：n = blocks，output 指向单元素 d_result。
        reduce_sum_kernel<<<1, threads>>>(d_block_sums, d_result, blocks);
        CUDA_CHECK(cudaGetLastError());
    };

    // ---------------- Warmup ----------------
    for (int i = 0; i < 10; ++i) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------------- CUDA Event 计时（含两次 Launch） ----------------
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int iterations = 50;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float avg_ms = total_ms / iterations;

    // Reduce 每个元素只读 4 字节（最后只写一个结果），有效带宽按 N*4 字节算
    const double effective_gbps =
        static_cast<double>(bytes) / (avg_ms * 1e-3) / 1e9;

    cout << fixed << setprecision(6)
         << "Average Kernel time: " << avg_ms << " ms (" << iterations
         << " iters)\n"
         << "Effective bandwidth: " << effective_gbps << " GB/s\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // ---------------- 取回结果 ----------------
    float gpu_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&gpu_sum, d_result, sizeof(float),
                          cudaMemcpyDeviceToHost));

    // CPU 参考结果用 double 累加，减少参考值本身的误差
    double cpu_sum = 0.0;
    double abs_sum = 0.0;
    for (float x : h_A) {
        cpu_sum += static_cast<double>(x);
        abs_sum += fabs(static_cast<double>(x));
    }

    const double abs_err = fabs(static_cast<double>(gpu_sum) - cpu_sum);
    // 浮点加法不满足结合律，GPU 树形归约的相加顺序和 CPU 串行不同，
    // 所以用误差界判断：误差不超过 1e-4 * sum(|A[i]|) 认为是正确的
    const double tol = 1e-4 * abs_sum;
    const bool correct = abs_err <= tol;

    cout << setprecision(4)
         << "GPU sum (float): " << gpu_sum << '\n'
         << "CPU sum (double): " << cpu_sum << '\n'
         << "Absolute error: " << scientific << abs_err
         << " (tolerance " << tol << ')' << fixed << '\n'
         << "Result: " << (correct ? "PASSED" : "FAILED") << '\n';

    // 把高精度结果单独打成一行，方便 verify_torch.py 解析
    cout << setprecision(9) << "Sum: " << gpu_sum << '\n';

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_block_sums));
    CUDA_CHECK(cudaFree(d_result));
    return correct ? 0 : 1;
}
