// Day 7 / 实验 1：CUDA C++ Vector Add —— C[i] = A[i] + B[i]
//
// 编译：
//   nvcc -O3 vector_add.cu -o vector_add
// 运行：
//   ./vector_add                     # N=1048576, threads=256
//   ./vector_add 1000 256            # 指定 N 和 Block Size
//   ./vector_add 1048576 256 --blocks 64   # 用 64 个 Block 的 Grid-Stride Loop 版本
//   ./vector_add 1048576 256 --dump out.bin # 把结果写到文件，交给 verify_torch.py 校验

#include <cuda_runtime.h>  // CUDA Runtime API：cudaMalloc / cudaMemcpy / cudaEvent...

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

// ---------------------------------------------------------------
// 错误检查宏：CUDA API 出错时打印错误信息和行号并退出。
// 注意：它检查的是「调用那一刻」的错误；异步 Kernel 的错误需要用
// cudaGetLastError()（启动后立刻查）或后续同步 API 来发现。
// ---------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            cerr << "CUDA Error: " << cudaGetErrorString(err__)          \
                      << " (" << #call << ") at " << __FILE__ << ":"          \
                      << __LINE__ << endl;                               \
            exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------
// Kernel 1：每个 Thread 处理一个元素
//
// __global__ 表示这是 GPU 上执行的 Kernel，由 Host 用 <<<grid, block>>> 启动。
// 三个指针都是 Device 内存的地址（由 cudaMalloc 申请）。
// ---------------------------------------------------------------
__global__ void vector_add(const float* A, const float* B, float* C, int n) {
    // 一维全局索引：blockIdx.x 是当前 Block 编号，threadIdx.x 是 Block 内线程编号
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 边界检查：grid 是向上取整的，最后一小部分线程可能 idx >= n，
    // 不做检查就会越界读写 Device 内存。
    if (idx < n) {
        C[idx] = A[idx] + B[idx];
    }
}

// ---------------------------------------------------------------
// Kernel 2：Grid-Stride Loop
//
// 不要求线程数 >= N：线程以「整个 Grid 的总线程数」为步长跨步处理元素。
// 好处是可以用很少的 Block 处理任意大的 N，且同一轮里相邻线程访问相邻元素，
// 仍然保持良好的访存合并（coalescing）。
// ---------------------------------------------------------------
__global__ void vector_add_grid_stride(const float* A, const float* B, float* C,
                                       int n) {
    const int stride = blockDim.x * gridDim.x;  // 总线程数 = 每块线程数 * 块数
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += stride) {
        C[idx] = A[idx] + B[idx];
    }
}

// ---------------------------------------------------------------
// Host 端的数据初始化。用确定的规律生成数据，方便 CPU 和 PyTorch 复现同样的输入。
// 数值都取 0.25 / 0.5 的整数倍，在 float32 下可以精确表示。
// ---------------------------------------------------------------
static void init_inputs(vector<float>& A, vector<float>& B) {
    const int n = static_cast<int>(A.size());
    for (int i = 0; i < n; ++i) {
        A[i] = (i % 17) * 0.25f - 2.0f;
        B[i] = (i % 13) * 0.5f + 1.0f;
    }
}

int main(int argc, char** argv) {
    // ---------------- 1. 解析参数 ----------------
    int n = 1 << 20;         // 默认 N = 1,048,576
    int threads = 256;       // 默认每个 Block 256 个 Thread
    int stride_blocks = 0;   // >0：使用 Grid-Stride 版本，并指定 Block 数量
    string dump_path;   // 非空：把结果 C 写到文件

    vector<string> pos_args;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            stride_blocks = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else {
            pos_args.push_back(argv[i]);
        }
    }
    if (pos_args.size() >= 1) n = atoi(pos_args[0].c_str());
    if (pos_args.size() >= 2) threads = atoi(pos_args[1].c_str());

    // ---------------- 2. 查询设备属性并做合法性检查 ----------------
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    if (n <= 0 || threads <= 0 || threads > prop.maxThreadsPerBlock) {
        cerr << "Invalid N (" << n << ") or block size (" << threads
                  << ", max " << prop.maxThreadsPerBlock << ")\n";
        return 1;
    }

    // 普通版本的 Grid 大小：向上取整 (N + threads - 1) / threads，
    // 这样保证 threads * blocks >= N。注意写成 1 + (N-1)/threads 可以避免加法溢出。
    int blocks = 1 + (n - 1) / threads;
    if (stride_blocks > 0) {
        // Grid-Stride 版本不需要这么多 Block，但不能超过设备 Grid 上限
        blocks = min(stride_blocks, prop.maxGridSize[0]);
    } else if (blocks > prop.maxGridSize[0]) {
        cerr << "Grid too large: " << blocks << " > " << prop.maxGridSize[0]
                  << "\n";
        return 1;
    }
    const bool use_stride = stride_blocks > 0;

    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    // ---------------- 3. 在 CPU 上准备输入数据 ----------------
    vector<float> h_A(n), h_B(n), h_C(n);
    init_inputs(h_A, h_B);

    // ---------------- 4. 在 GPU 上申请显存 ----------------
    // cudaMalloc 返回的指针只能给 GPU 用，CPU 不能直接解引用。
    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // ---------------- 5. Host -> Device 拷贝输入 ----------------
    // 参数顺序：目标在前，源在后，大小是字节数。
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    cout << "GPU: " << prop.name << '\n'
              << "N: " << n << '\n'
              << "Threads per Block: " << threads << '\n'
              << "Blocks per Grid: " << blocks << '\n'
              << "Kernel: " << (use_stride ? "grid-stride loop" : "one-element-per-thread")
              << '\n';

    // 把一次 Kernel Launch 封装成 lambda，方便后面复用。
    auto launch = [&]() {
        if (use_stride) {
            vector_add_grid_stride<<<blocks, threads>>>(d_A, d_B, d_C, n);
        } else {
            vector_add<<<blocks, threads>>>(d_A, d_B, d_C, n);
        }
        // Kernel Launch 是异步的，启动后的语法/配置错误通过 cudaGetLastError 检查
        CUDA_CHECK(cudaGetLastError());
    };

    // ---------------- 6. Warmup（预热） ----------------
    // 第一次 Launch 往往包含上下文初始化、指令缓存加载等额外开销，不计入计时。
    for (int i = 0; i < 10; ++i) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------------- 7. 用 CUDA Event 计时 ----------------
    // 注意不能直接用 CPU 时钟包住 Launch：Launch 提交完就返回了，GPU 可能还没算完。
    // Event 记录的是 GPU 时间线上的时间戳。
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int iterations = 100;
    CUDA_CHECK(cudaEventRecord(start));  // 在默认 Stream 上记录开始时间戳
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));   // 记录结束时间戳
    CUDA_CHECK(cudaEventSynchronize(stop));  // Host 等待 stop 完成，才能读取时间

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float avg_ms = total_ms / iterations;

    // 有效带宽 = 总读写字节数 / 时间。
    // 每个元素：读 A(4B) + 读 B(4B) + 写 C(4B) = 12 字节。
    const double total_bytes = 3.0 * static_cast<double>(bytes);
    const double effective_gbps = total_bytes / (avg_ms * 1e-3) / 1e9;

    cout << "Average Kernel time: " << avg_ms << " ms (" << iterations
              << " iters)\n"
              << "Effective bandwidth: " << effective_gbps << " GB/s\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // ---------------- 8. Device -> Host 拷贝结果 ----------------
    // 默认 Stream 的阻塞式拷贝会等前面的 Kernel 完成，之后 CPU 才能读 h_C。
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // ---------------- 9. 正确性校验（和 CPU 参考结果比较） ----------------
    // 用 float 计算：A、B 都是二进制可精确表示的 0.25 倍数，
    // 所以 CPU 和 GPU 结果应该逐位相等；这里仍用 1e-5 容差更通用。
    bool correct = true;
    const float eps = 1e-5f;
    int first_bad = -1;
    for (int i = 0; i < n; ++i) {
        const float ref = h_A[i] + h_B[i];
        if (abs(h_C[i] - ref) > eps) {
            correct = false;
            first_bad = i;
            break;
        }
    }
    cout << "Result: " << (correct ? "PASSED" : "FAILED") << '\n';
    if (!correct) {
        cout << "  first mismatch at " << first_bad << ": got " << h_C[first_bad]
                  << ", expected " << (h_A[first_bad] + h_B[first_bad]) << '\n';
    } else {
        cout << "C[0] = " << h_C[0] << ", C[N-1] = " << h_C[n - 1] << '\n';
    }

    // ---------------- 10. 可选：导出结果给 PyTorch 校验 ----------------
    if (!dump_path.empty()) {
        FILE* fp = fopen(dump_path.c_str(), "wb");
        if (!fp) {
            cerr << "Failed to open " << dump_path << " for writing\n";
            return 1;
        }
        fwrite(h_C.data(), sizeof(float), static_cast<size_t>(n), fp);
        fclose(fp);
        cout << "Wrote " << n << " floats to " << dump_path << '\n';
    }

    // ---------------- 11. 释放 Device 内存 ----------------
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    // h_A / h_B / h_C 是 vector，离开作用域自动释放
    return correct ? 0 : 1;
}
