# Day 7：CUDA Kernel 编程

> AI Infra / 大模型推理方向学习笔记。基于 Day 7 原讲解整理，补充 Day 6 的 Warp、SM 与 CUDA 编程模型之间的联系。

## 学习目标

- 理解 Kernel Launch 的语法与执行过程。
- 掌握 Grid、Block、Thread 的索引计算，理解 Warp 与 SM 的关系。
- 掌握 Host / Device 内存的申请、复制与释放。
- 理解 CUDA 的同步、异步与 Stream。
- 使用 CUDA Event 测量 GPU 工作时间。
- 独立完成向量加法、Grid-Stride Loop 和性能对比实验。

## 1. CUDA 程序的整体执行流程

以向量加法为例：`C[i] = A[i] + B[i]`。

普通 C++ 循环通常由一个 CPU 线程依次处理元素：

```cpp
for (int i = 0; i < N; i++) {
    C[i] = A[i] + B[i];
}
```

CUDA 可以将元素分配给大量 GPU 线程并行处理。

```text
CPU / Host：准备数据，申请 GPU 内存
    ↓ Host to Device (H2D)
GPU / Device：接收 Kernel Launch，调度 Block，执行计算
    ↓ Device to Host (D2H)
CPU / Host：获取结果、验证、释放资源
```

Host 是 CPU 及其执行环境，Device 是 GPU 及其执行环境。Kernel 是由 CUDA 线程执行的 GPU 函数。Kernel Launch 是提交 Kernel 执行任务的过程。

## 2. Kernel Launch

### 2.1 CUDA 函数修饰符

普通 C++ 函数：

```cpp
void add(int a, int b, int* c) {
    *c = a + b;
}
```

CUDA Kernel（此示例仅启动一个线程，避免多个线程写同一地址）：

```cpp
__global__ void add(int a, int b, int* c) {
    *c = a + b;
}
// 在 Host 代码中调用，d_c 指向已申请的设备内存
// add<<<1, 1>>>(1, 2, d_c);
```

| 修饰符 | 执行位置 | 调用位置 |
|---|---|---|
| `__global__` | Device | 通常由 Host 以 Kernel Launch 方式调用 |
| `__device__` | Device | Device |
| `__host__` | Host | Host，普通 C++ 函数默认如此 |
| `__host__ __device__` | Host 和 Device 各编译一份 | 对应执行环境 |

### 2.2 启动配置

```cpp
myKernel<<<4, 256>>>(args);
```

表示 4 个 Block，每个 Block 256 个 Thread，共 1024 个逻辑线程。不是 GPU 必须有 1024 个物理核心，也不代表这些线程全部在同一时刻执行。

完整配置：

```cpp
kernel<<<grid, block, dynamicSharedMemoryBytes, stream>>>(args);
```

| 参数 | 含义 |
|---|---|
| `grid` | Grid 的维度，即各维 Block 数量 |
| `block` | Block 的维度，即各维 Thread 数量 |
| `dynamicSharedMemoryBytes` | 每个 Block 的动态 Shared Memory 字节数，默认 0 |
| `stream` | CUDA Stream，默认使用默认 Stream |

例如 `myKernel<<<4, 256, 1024, 0>>>()` 为每个 Block 指定 1024 字节动态 Shared Memory。动态 Shared Memory 可在 Kernel 中通过 `extern __shared__` 声明使用。

## 3. Grid / Block / Warp / Thread 与 SM

### 3.1 软件编程模型和硬件执行模型

Day 7 首先学习软件可显式组织的三级结构：

```text
Grid  ── 一次 Kernel Launch 的所有 Block
 └── Block  ── 一组可以协作的 Thread
      └── Thread  ── 执行 Kernel 的逻辑线程
```

Day 6 关注 GPU 如何执行这些线程。Warp 并未消失，而是由 SM 自动组织和调度的线程分组。

```text
逻辑线程组织（加入 Warp）         硬件执行关系
Grid                            GPU
 └── Block                      ├── SM 0
      └── Warp                  │    ├── Block A 的 Warps
           └── Thread           │    └── Block B 的 Warps
                                └── SM 1 ...
```

一个普通 Thread Block 在一个 SM 上执行，不会拆成多个 SM 各执行一部分；一个 SM 可以同时驻留多个 Block，数量受寄存器、Shared Memory、最大线程数等资源限制。Block 之间没有固定的执行顺序，也不保证同时驻留。

### 3.2 Warp 如何划分

NVIDIA GPU 的 Warp Size 为 32。Block 中连续的线性线程编号被划分到同一个 Warp，不跨 Block 合并。

对于 `myKernel<<<4, 256>>>()`：

- 1 个 Grid，4 个 Block。
- 每个 Block 256 个 Thread、8 个 Warp。
- 整个 Grid 有 1024 个 Thread、32 个 Warp（不代表同时执行）。

| Block 内 Warp 编号 | Block 内线性 Thread 编号 |
|---|---|
| 0 | 0–31 |
| 1 | 32–63 |
| 2 | 64–95 |
| 3 | 96–127 |
| 4 | 128–159 |
| 5 | 160–191 |
| 6 | 192–223 |
| 7 | 224–255 |

一维 Block 内可以计算：

```cpp
int warpId = threadIdx.x / warpSize;
int laneId = threadIdx.x % warpSize;
```

`warpSize` 是 CUDA 内置变量。对于二维、三维 Block，应先计算线性线程编号：

```cpp
int tid = threadIdx.x + blockDim.x *
          (threadIdx.y + blockDim.y * threadIdx.z);
int warpId = tid / warpSize;
int laneId = tid % warpSize;
```

每个 Block 的 Warp 数为 `ceil(threadsPerBlock / 32)`。例如 100 个 Thread 需要 4 个 Warp，最后一个 Warp 只有 4 个有效线程，其他 28 个 lane 不参与该 Block 的计算。因此 128、256 等 32 的倍数通常是合理的 Block Size 起点，但不是越大越好。

### 3.3 SIMT 与 Warp Divergence

SM 中的 Warp Scheduler 为就绪 Warp 发射指令。SIMT 允许程序员编写单线程视角的代码，同一个 Warp 中参与某条指令的线程并行执行该指令，但各线程的数据、寄存器状态和控制流可以不同。

```cpp
if (threadIdx.x % 2 == 0) {
    // 路径 A
} else {
    // 路径 B
}
```

同一 Warp 内奇偶线程可能走不同路径，形成 Warp Divergence。不同路径上的线程可能分批执行，降低有效 lane 利用率（实际情况也取决于编译器优化）。Volta 及之后架构支持 Independent Thread Scheduling，不应假定 Warp 内线程始终隐式同步。

Warp 也可以参与显式编程，例如 `__syncwarp()`、`__shfl_down_sync()` 等。今天的基础向量加法不需要这些操作，后续学习 Reduction、Softmax、Attention 时再深入。

### 3.4 四个 CUDA 内置索引变量

| 变量 | 含义 |
|---|---|
| `threadIdx` | Thread 在当前 Block 内的坐标 |
| `blockIdx` | Block 在当前 Grid 内的坐标 |
| `blockDim` | Block 的各维线程数 |
| `gridDim` | Grid 的各维 Block 数 |

一维全局索引：

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

假设 `blockIdx.x=2`、`blockDim.x=256`、`threadIdx.x=10`，全局索引为 `2*256+10=522`。

例：打印索引（在 Host 端调用后同步，输出顺序不保证）：

```cpp
__global__ void printIndex() {
    printf("block=%u, thread=%u\n", blockIdx.x, threadIdx.x);
}
// printIndex<<<2, 4>>>();
// cudaDeviceSynchronize();
```

| Block | Thread | 全局编号 |
|---|---|---|
| 0 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 1 | 0, 1, 2, 3 | 4, 5, 6, 7 |

### 3.5 一维向量加法与边界检查

```cpp
__global__ void vectorAdd(const float* A, const float* B,
                          float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
```

Host 端配置（假设 N > 0 且设备内存已准备好）：

```cpp
int threads = 256;
int blocks = (N + threads - 1) / threads;
vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
```

当 N=1000 时，向上取整得到 4 个 Block，共 1024 个 Thread；编号 1000–1023 的线程必须跳过数组访问，防止越界。

### 3.6 二维索引：矩阵加法

```cpp
__global__ void matrixAdd(const float* A, const float* B,
                          float* C, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < height && col < width) {
        int idx = row * width + col; // 行优先连续存储
        C[idx] = A[idx] + B[idx];
    }
}
```

Host 启动配置：

```cpp
dim3 block(16, 16);
dim3 grid((width + 15) / 16, (height + 15) / 16);
matrixAdd<<<grid, block>>>(d_A, d_B, d_C, width, height);
```

一个 Block 有 256 个 Thread，x 对应列，y 对应行。二维 Block 同样按 x 优先的线性顺序组织 Warp，不是每一行必然对应一个 Warp。

## 4. Host 与 Device 内存

### 4.1 内存空间与命名习惯

对实验室常见的独立 NVIDIA GPU，普通 Host 内存与 Device 显存通常是不同的物理存储资源。CPU 端变量可以保存 Device 指针，但不能把普通 `cudaMalloc` 返回的指针当作普通 CPU 数组直接解引用。

```cpp
float* h_A = new float[N];
float* d_A = nullptr;
cudaMalloc(&d_A, N * sizeof(float));
```

`h_`、`d_` 是命名习惯，不是语法要求。

### 4.2 常用内存 API

| API | 作用 |
|---|---|
| `cudaMalloc(&ptr, bytes)` | 申请 Device 内存，内容未初始化 |
| `cudaFree(ptr)` | 释放 Device 内存 |
| `cudaMemcpy(dst, src, bytes, kind)` | 按指定方向复制数据 |
| `cudaMallocManaged(&ptr, bytes)` | 申请 Unified Memory |

| 复制方向 | 常量 |
|---|---|
| Host → Device | `cudaMemcpyHostToDevice` |
| Device → Host | `cudaMemcpyDeviceToHost` |
| Device → Device | `cudaMemcpyDeviceToDevice` |
| Host → Host | `cudaMemcpyHostToHost` |

注意 `cudaMemcpy` 的参数顺序是目标在前、源在后，大小以字节为单位。

### 4.3 向量加法的内存流程

```cpp
size_t bytes = N * sizeof(float);
float* h_A = new float[N];
float* h_B = new float[N];
float* h_C = new float[N];
for (int i = 0; i < N; ++i) {
    h_A[i] = 1.0f;
    h_B[i] = 2.0f;
}
float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
cudaMalloc(&d_A, bytes);
cudaMalloc(&d_B, bytes);
cudaMalloc(&d_C, bytes);
cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
// 使用 h_C 中的结果
cudaFree(d_A);
cudaFree(d_B);
cudaFree(d_C);
delete[] h_A;
delete[] h_B;
delete[] h_C;
```

此处使用默认 Stream 的阻塞式 D2H 拷贝，在调用返回后 Host 可以读取结果。完整实验应检查每个 CUDA API 的返回值。

### 4.4 Unified Memory

```cpp
float* A = nullptr;
cudaMallocManaged(&A, N * sizeof(float));
A[0] = 10.0f;
// 启动 GPU Kernel，使用相同指针 A
// cudaDeviceSynchronize();  // 确保 GPU 完成后再从 CPU 读取
cudaFree(A);
```

统一内存提供 CPU/GPU 可访问的统一指针，但不意味着使用同一物理内存或没有访问成本。数据可能发生迁移或远程访问，行为依赖设备和系统。高性能推理通常需要关注数据驻留位置，避免不必要的迁移和拷贝。

## 5. 同步与异步

### 5.1 Kernel Launch 通常对 Host 异步

```cpp
vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
std::cout << "Kernel submitted!" << std::endl;
```

这条打印语句执行时，GPU 可能尚未完成计算。

```text
时间 →
CPU: 提交 Kernel | 执行其他 CPU 工作 ........
GPU:              | Kernel 执行 ............. | 完成
```

异步允许 CPU 准备下一批数据，同时 GPU 处理当前批次。它不意味着所有 GPU 工作都并发执行。

### 5.2 CUDA Stream

Stream 是一系列有序的 GPU 工作。同一个 Stream 中的操作遵循顺序；不同 Stream 中的操作在依赖和硬件资源允许时可能重叠执行。

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
vectorAdd<<<blocks, threads, 0, stream>>>(d_A, d_B, d_C, N);
cudaStreamSynchronize(stream);
cudaStreamDestroy(stream);
```

若希望 H2D / D2H 与计算真正重叠，通常需 `cudaMemcpyAsync`、页锁定（Pinned）Host 内存、合适的 Stream 组织及硬件支持。例如 `cudaMallocHost` / `cudaFreeHost` 用于申请和释放页锁定内存。还要确保异步操作完成前不修改或释放正在使用的缓冲区。

`cudaMemcpy` 的具体 Host 同步行为与方向及内存类型有关，不宜简单理解为所有 CUDA API 都同步或都异步。

### 5.3 常见 Host 同步 API

| API | 等待范围 |
|---|---|
| `cudaDeviceSynchronize()` | 当前设备上下文此前提交的工作 |
| `cudaStreamSynchronize(stream)` | 指定 Stream 中此前提交的工作 |
| `cudaEventSynchronize(event)` | 指定 Event 所记录的工作完成 |
| `cudaStreamWaitEvent(stream, event, 0)` | 建立 Stream 间设备侧依赖，不要求 Host 阻塞等待 |

同步不是越多越好。不必要的 `cudaDeviceSynchronize()` 可能破坏 CPU/GPU 流水线、限制并发。

### 5.4 GPU Kernel 内同步：`__syncthreads()`

```cpp
__global__ void example(float* out) {
    __shared__ int data[256];
    int tid = threadIdx.x;
    data[tid] = tid;
    __syncthreads();
    out[blockIdx.x * blockDim.x + tid] = data[255 - tid];
}
// 此示例要求每个 Block 恰好 256 个 Thread，out 大小足够。
```

Block 内线程先写 Shared Memory，再经同步点读取其他线程写入的数据。`__syncthreads()` 同时提供相应的 Block 内内存可见性保证，不能用于普通 Grid 的所有 Block 之间同步。避免只有部分线程进入的条件分支内调用 Block 屏障。

| 同步操作 | 使用位置 | 范围 |
|---|---|---|
| `cudaDeviceSynchronize()` | Host | 当前设备上下文 |
| `cudaStreamSynchronize()` | Host | Stream |
| `cudaEventSynchronize()` | Host | Event |
| `__syncthreads()` | Device | Block |
| `__syncwarp()` | Device | 指定 Warp 内参与线程 |

## 6. CUDA Event 计时

### 6.1 为什么不能直接用 CPU 时钟测 Kernel

```cpp
auto start = std::chrono::steady_clock::now();
vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
auto end = std::chrono::steady_clock::now();
```

由于 Launch 通常异步，这样主要测量 Host 提交调用的耗时，不能当作 GPU 完成计算所花的时间。

若要测量端到端 Host 观察到的延迟，应在开始前清理此前的工作，并在结束计时之前等待目标工作完成。这样的测量会包含提交、同步等开销。

### 6.2 CUDA Event 标准计时方法

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);
cudaEventRecord(start);
vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms = 0;
cudaEventElapsedTime(&ms, start, stop);
printf("GPU time: %f ms\n", ms);
cudaEventDestroy(start);
cudaEventDestroy(stop);
```

开始和结束 Event 应记录在待测 Kernel 所属的同一个 Stream 中。这里三者都使用默认 Stream。Event 的记录也是异步的，因此读取时间前应确保相关 Event 已完成。

```text
同一 Stream 的 GPU 时间线：
    [start Event] → [Kernel] → [stop Event]
    |<----------- 时间间隔 ----------->|
```

### 6.3 性能测试注意事项

- Warmup：先运行若干次，减少首次初始化、频率变化等影响。
- 重复多次：例如 100 次，取平均，必要时报告多轮中位数。
- 明确范围：纯 Kernel 计时不应把 H2D、D2H 放入区间；端到端延迟使用 CPU 时钟和必要同步。
- Event 测的是两个 GPU 时间戳的间隔，可能含调度等待、其他工作干扰或提交不及时造成的空隙，不是指令级纯执行时间。
- 在共享服务器上尽量选择空闲 GPU，记录 GPU 型号、数据规模、Block Size 和 CUDA 环境。

## 7. 完整实战：向量加法与 CUDA Event 计时

文件名：`day7_vector_add.cu`。

```cpp
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                                 \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl;   \
        std::exit(EXIT_FAILURE);                             \
    }                                                        \
} while (0)

__global__ void vectorAdd(const float* A, const float* B,
                          float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : (1 << 20);
    const int threads = argc > 2 ? std::atoi(argv[2]) : 256;
    cudaDeviceProp prop{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (N <= 0 || threads <= 0 || threads > prop.maxThreadsPerBlock) {
        std::cerr << "Invalid N or block size\n";
        return 1;
    }
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);
    const int blocks = 1 + (N - 1) / threads;
    if (blocks > prop.maxGridSize[0]) {
        std::cerr << "Grid too large\n";
        return 1;
    }

    // 1. CPU 内存和输入数据
    std::vector<float> h_A(N, 1.0f), h_B(N, 2.0f), h_C(N);

    // 2. GPU 显存
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // 3. Host -> Device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    std::cout << "GPU: " << prop.name << '\n'
              << "N: " << N << '\n'
              << "Threads per Block: " << threads << '\n'
              << "Blocks per Grid: " << blocks << '\n';

    // 4. Warmup
    for (int i = 0; i < 10; ++i) {
        vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. CUDA Event 计时
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    const int iterations = 100;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iterations;
    std::cout << "Total GPU time: " << ms << " ms\n"
              << "Average Kernel time: " << avg_ms << " ms\n";
    if (avg_ms > 0) {
        double effectiveGBps = 3.0 * bytes / (avg_ms * 1e6);
        std::cout << "Effective bandwidth: " << effectiveGBps << " GB/s\n";
    }

    // 6. Device -> Host
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // 7. 验证结果：这里 1.0f + 2.0f 恰好等于 3.0f
    bool correct = true;
    for (float x : h_C) {
        if (x != 3.0f) {
            correct = false;
            break;
        }
    }
    std::cout << "Result: " << (correct ? "PASSED" : "FAILED") << '\n';
    std::cout << "C[0]: " << h_C[0] << '\n';

    // 8. 释放资源，Host vector 由 RAII 自动管理
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return correct ? 0 : 1;
}
```

编译运行（在有 NVIDIA GPU 和可用 CUDA Toolkit 的 Linux 环境中）：

```bash
conda activate infraLearning
nvidia-smi
nvcc --version
nvcc -O3 day7_vector_add.cu -o day7_vector_add
./day7_vector_add
./day7_vector_add 1000 256
./day7_vector_add 1048576 128
```

预期正确性输出 `Result: PASSED`、`C[0]: 3`。具体时间与带宽由实际 GPU 和运行环境决定。

`cudaGetLastError()` 用于检查 Launch 等错误；异步执行中发生的错误还需要通过后续同步或相关 API 检查。

有效带宽（算法层面的读写量 / 时间）：每个 FP32 元素读取 A、B 各 4 字节，写入 C 4 字节，共 12 字节。计算公式为 `12*N / (avg_ms*1e6)` GB/s（十进制）。它不等同于实测 DRAM 带宽，缓存命中会影响结果。

## 8. Grid-Stride Loop

普通向量加法中每个 Thread 负责一个元素。也可以让每个 Thread 以整个 Grid 的线程总数为步长，处理多个元素。

```cpp
__global__ void vectorAddStride(const float* A, const float* B,
                                float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}
```

假设 4 个 Block，每个 256 个 Thread，步长是 1024：

```text
Thread 0：0, 1024, 2048, ...
Thread 1：1, 1025, 2049, ...
Thread 2：2, 1026, 2050, ...
```

这种模式允许限制 Grid 大小，并且在每轮中相邻线程仍访问相邻数组元素，有利于合并访存。它不保证比普通实现快，应通过实验比较。

## 9. Day 7 实验任务

- [ ] 实验 1：打印 `blockIdx`、`threadIdx`、`warpId`、`laneId`，理解线程组织。
- [ ] 实验 2：实现向量加法，验证 N=1000 时边界检查正确。
- [ ] 实验 3：固定 N，分别测试 Block Size 为 64、128、256、512、1024（以设备支持为准）。
- [ ] 实验 4：测试 N=1024、65536、1048576、16777216 的性能。
- [ ] 实验 5：使用 CUDA Event 统计平均 Kernel 时间和有效带宽。
- [ ] 实验 6：实现 Grid-Stride Loop，比较普通实现与限制 Grid 大小的实现。
- [ ] 实验 7：阅读 NVIDIA CUDA Programming Guide 中的 Programming Model、SIMT、Hardware Multithreading。

可用 Bash 循环运行实验：

```bash
for n in 1024 65536 1048576 16777216; do
    for t in 64 128 256 512 1024; do
        ./day7_vector_add "$n" "$t"
    done
done
```

| N | Block Size | Grid Size | 平均 Kernel 时间(ms) | 有效带宽(GB/s) |
|---:|---:|---:|---:|---:|
| 1024 | 128 | 8 | 待测 | 待测 |
| 1024 | 256 | 4 | 待测 | 待测 |
| 65536 | 128 | 512 | 待测 | 待测 |
| 65536 | 256 | 256 | 待测 | 待测 |
| 1048576 | 256 | 4096 | 待测 | 待测 |
| 1048576 | 512 | 2048 | 待测 | 待测 |

重点观察：Block Size 并非越大越快；小规模计算容易受 Launch 和调度开销影响；大规模向量加法通常受访存限制；Occupancy 较高也不必然代表性能最佳。

## 10. 与 AI Infra / 大模型推理的联系

| 今日知识 | 推理 Infra 中的应用 |
|---|---|
| Kernel Launch | 启动 Attention、GEMM、RMSNorm 等 GPU 运算 |
| Grid / Block / Thread | 将 Token、Head、矩阵元素映射到并行线程 |
| Warp / SIMT | Warp Reduction、访存合并、减少分支发散 |
| Host / Device 内存 | 权重、KV Cache、输入输出的设备内存管理 |
| Stream 与异步 | CPU 调度与 GPU 执行重叠、计算与通信重叠 |
| CUDA Event | 测量 GPU 延迟、定位性能瓶颈 |
| Grid-Stride Loop | 处理大规模张量数据 |
| Fused Kernel | 减少 Launch 次数和中间数据读写 |
| CUDA Graph | 重放一系列 GPU 操作，减少重复 Host 提交开销 |

后续学习 FlashAttention、GEMM、Reduction、Softmax 和 vLLM CUDA Kernel 时，今天的线程索引、Warp 和内存管理知识会反复出现。

## 11. 复习小便签

```text
Kernel：__global__ 修饰的 GPU 函数
Launch：kernel<<<grid, block>>>(args)
逻辑层级：Grid → Block → Thread
执行分组：Block → Warp（32 Threads）→ Thread
硬件：GPU → SM → Warp Scheduler

全局索引：blockIdx.x * blockDim.x + threadIdx.x
Grid 大小：(N + threads - 1) / threads
边界检查：if (idx < N)
Warp 编号：线性线程编号 / 32
Lane 编号：线性线程编号 % 32

显存：cudaMalloc / cudaFree
复制：cudaMemcpy(dst, src, bytes, kind)
Launch 通常对 Host 异步
同一 Stream 有序，不同 Stream 可能并发
Host 等待：cudaDeviceSynchronize / cudaStreamSynchronize
Block 同步：__syncthreads()
Warp 同步：__syncwarp()
GPU 计时：Event Record → Kernel → Event Record → Synchronize → ElapsedTime
```

核心思想：程序员以 Thread 为视角编写 Kernel，通过 Grid 和 Block 组织任务；GPU 将 Block 分配给 SM，再按 Warp 调度执行。

## 12. 自测题

1. `myKernel<<<8, 256>>>()` 启动多少 Thread、多少 Warp？为什么不等于物理核心数？
2. N=1000、Block Size=256 时，需要多少 Block？为什么需要边界检查？
3. 为什么直接使用 `std::chrono` 包围 Kernel Launch 可能测不准 GPU 时间？
4. Block Size=100 时有几个 Warp？最后一个 Warp 有多少有效线程？
5. `__syncthreads()` 能否同步不同 Block？与 `cudaDeviceSynchronize()` 有什么区别？
6. 一个 Block 能否拆到多个 SM 上执行？一个 SM 能否驻留多个 Block？

参考答案：1. 2048 Thread、64 Warp，是逻辑任务数量；2. 4 个 Block，额外 24 个线程需避免越界；3. Launch 通常对 Host 异步；4. 4 个 Warp，最后 4 个有效线程；5. 不能，前者是 Device 端 Block 屏障，后者是 Host 端设备工作等待；6. 普通 Block 不拆分，SM 可以驻留多个 Block（受资源限制）。

## 13. 官方文档延伸阅读

- [NVIDIA CUDA Programming Guide — Programming Model / Warps and SIMT](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [NVIDIA CUDA Programming Guide — Advanced Kernel Programming / Hardware Multithreading](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)
- [NVIDIA CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html)

整理说明：保留原 Day 7 的学习范围、代码和实验任务，使用 Markdown 表格及文本示意图替代聊天界面的交互组件；新增 Warp 细节、Stream 依赖说明、有效带宽和可传参实验代码。示例未在实际 NVIDIA GPU 上编译或运行，性能数据请以服务器实测为准。
