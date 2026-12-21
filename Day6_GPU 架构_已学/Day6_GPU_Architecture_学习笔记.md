# Day 6：GPU 架构深入学习

> 学习目标：理解 GPU 如何执行 CUDA
> 程序、线程如何组织、数据存储在哪里，以及 GPU Kernel
> 为什么会受到计算能力、显存带宽和资源占用率的限制。
>
> 面向方向：AI Infra / 大模型推理 Infra。

------------------------------------------------------------------------

## 目录

1.  [GPU 与 CPU 执行模型](#一gpu-与-cpu-执行模型)
2.  [SM、Warp、Thread Block](#二smwarpthread-block)
3.  [GPU 内存体系](#三gpu-内存体系registershared-memoryglobal-memory)
4.  [Occupancy（占用率）](#四occupancy占用率)
5.  [Memory Bandwidth（显存带宽）](#五memory-bandwidth显存带宽)
6.  [GPU 架构与大模型推理](#六把-gpu-架构知识联系到大模型推理)
7.  [代码实验](#七今天需要完成的代码实验)
8.  [知识总结与面试题](#八day-6-知识总结与面试重点)
9.  [CUDA 补充知识：语言与硬件要求](#九cuda-补充知识语言与硬件要求)
10. [Day 6 学习成果检查](#十day-6-学习成果检查)

------------------------------------------------------------------------

# 一、GPU 与 CPU 执行模型

## 1. CPU 和 GPU 的设计目标

CPU 和 GPU 都是处理器，但它们的设计目标不同：

-   **CPU：追求单个任务的低延迟**，擅长复杂逻辑、串行任务和控制密集型工作。
-   **GPU：追求大量任务的高吞吐**，擅长大规模数据并行计算。

例如，计算两个长度为 100 万的数组的逐元素加法：

\[ C\[i\] = A\[i\] + B\[i\] \]

CPU 可以使用多个核心分担数据；GPU
则可以组织大量线程，让不同线程负责不同元素。

需要注意：GPU
线程数量很大，并不意味着所有线程都能在同一时刻执行。线程会按照硬件资源限制分批驻留和调度。

## 2. CPU 与 GPU 架构对比

  -----------------------------------------------------------------------------------------
  对比维度                CPU                                GPU
  ----------------------- ---------------------------------- ------------------------------
  核心数量                相对较少                           大量计算执行单元

  单核能力                强，控制逻辑复杂                   更强调吞吐和并行

  控制逻辑                复杂，分支预测、乱序执行等能力强   更适合大量线程执行相似指令

  并行方式                多核并行、任务并行                 大规模数据并行

  缓存                    通常具有较大的多级缓存             具有 L1、L2 等缓存层级

  典型任务                操作系统、业务逻辑、复杂控制流     矩阵乘法、图像处理、深度学习
  -----------------------------------------------------------------------------------------

GPU 并不是简单地"比 CPU 核心更多"，而是采用了不同的芯片资源分配策略：CPU
更重视单线程响应和复杂控制，GPU 将更多资源用于并行计算和吞吐。

## 3. SIMT：GPU 的执行方式

SIMT 全称 **Single Instruction, Multiple Threads（单指令多线程）**。

可以先这样理解：一组线程通常执行相同的指令，但每个线程处理不同的数据。

例如：

``` cpp
int tid = threadIdx.x;
float a = A[tid];
float b = B[tid];
float c = a + b;
```

同一组线程中的不同线程分别读取不同位置的数据，并执行加法。

SIMT 与 SIMD 有联系，但并不完全相同。SIMD
通常描述一条指令操作多个数据元素；SIMT
则以线程为编程抽象，硬件将线程组织成执行组。

## 4. Latency Hiding（延迟隐藏）

GPU 访问显存时可能需要等待较长时间。如果一个 Warp
发出内存读取请求后必须等待，SM 不一定要一直空闲。

GPU 可以调度另一个已经准备好的 Warp 执行，从而用其他 Warp
的工作掩盖访存等待时间。

一个简化过程：

1.  Warp 0 发起 Global Memory 读取。
2.  Warp 0 等待数据返回。
3.  Warp Scheduler 选择 Warp 1 执行。
4.  Warp 1 暂停或等待时，再选择其他可执行 Warp。
5.  Warp 0 的数据返回后，Warp 0 重新成为可执行状态。

因此 GPU
需要大量线程，不只是为了同时做更多计算，也为了在部分线程等待时仍能让计算单元保持忙碌。

**关键理解：GPU 通过大量 Warp 的调度和切换隐藏访存及指令依赖延迟。**

------------------------------------------------------------------------

# 二、SM、Warp、Thread Block

## 1. CUDA 线程组织层级

CUDA 编程模型中的线程组织关系：

\[ Grid `\rightarrow `{=tex}Thread Block `\rightarrow `{=tex}Warp
`\rightarrow `{=tex}Thread \]

其中：

-   **Thread**：线程，执行具体指令。
-   **Warp**：线程束，NVIDIA GPU 中通常包含 32 个线程。
-   **Thread Block（Block）**：线程块，由多个线程组成，是 CUDA
    编程模型中的组织和协作单位。
-   **Grid**：网格，一次 Kernel Launch 所启动的所有 Block。
-   **SM（Streaming Multiprocessor）**：GPU 中实际承载和执行 Block
    的硬件计算单元。

SM 是硬件概念；Grid、Block、Thread 是 CUDA 编程模型中的组织概念；Warp 是
NVIDIA GPU 的执行组织单位。

## 2. SM（Streaming Multiprocessor）

SM 通常翻译为流式多处理器，可以将它理解为 GPU 内部的一个计算单元。

一个 SM 内部通常包含：

  硬件组件           作用
  ------------------ -------------------------------------
  CUDA Cores         执行常规整数和浮点运算
  Tensor Cores       加速矩阵乘法等特定类型的计算
  Warp Schedulers    选择可执行 Warp 并发射指令
  Register File      保存线程使用的寄存器
  Shared Memory      为同一个 Block 内的线程提供共享存储
  Load/Store Units   执行内存读写
  L1 Cache           缓存数据，减少部分访问延迟

不同 NVIDIA GPU 架构中的 SM 组成、数量和资源容量会不同。

例如，假设某 GPU 有 80 个 SM，而 Kernel 启动了 1000 个 Block。这些 Block
不会全部同时运行，而是根据 SM 资源情况分批调度。某个 Block
完成并释放资源后，后续 Block 才能进入对应 SM。

## 3. Warp（线程束）

NVIDIA GPU 中一个 Warp 通常包含 32 个线程。

例如，一个 Block 有 128 个线程：

\[ Warp数量 = 128 / 32 = 4 \]

线程分组如下：

-   Warp 0：Thread 0～31
-   Warp 1：Thread 32～63
-   Warp 2：Thread 64～95
-   Warp 3：Thread 96～127

Warp 是硬件调度和执行的重要单位。Warp Scheduler 会从驻留在 SM 上的 Warp
中选择当前可以执行的 Warp。

### Warp Divergence（分支分化）

示例：

``` cpp
if (thread_id % 2 == 0) {
    result = a + b;
} else {
    result = a * b;
}
```

同一个 Warp 中，一部分线程进入 `if` 分支，另一部分线程进入 `else`
分支，就可能发生 Warp Divergence。

在常见的分支执行情形下，硬件需要分别执行不同分支路径，并屏蔽当前不参与该路径的线程，之后再汇合。这会降低执行效率。

注意：

-   不是所有 `if` 都会产生 Warp Divergence。
-   如果一个 Warp 中的线程条件一致，通常不会出现 Warp 内部分化。
-   例如，同一个 Block 内所有线程的 `blockIdx.x` 相同，因此以
    `blockIdx.x` 为条件的分支通常对整个 Block 一致。

## 4. Thread Block（线程块）

Block 是 CUDA 编程模型中的线程组织单位。

Kernel 启动语法：

``` cpp
kernel<<<grid_size, block_size>>>();
```

其中：

-   `grid_size`：Grid 中的 Block 数量。
-   `block_size`：每个 Block 中的线程数量。

例如：

``` cpp
kernel<<<100, 256>>>();
```

表示 100 个 Block，每个 Block 256 个线程，总线程数为：

\[ 100 `\times 256`{=tex} = 25600 \]

每个 Block 中的 Warp 数量为：

\[ 256 / 32 = 8 \]

### Block 的两个重要作用

**（1）组织线程**

把大量线程划分成不同 Block，便于 GPU 调度。

**（2）线程协作**

同一个 Block 内的线程可以使用 Shared Memory 共享数据，也可以使用
`__syncthreads()` 做 Block 内同步。

示例：

``` cpp
__shared__ float cache[256];

cache[threadIdx.x] = input[threadIdx.x];

__syncthreads();

// 确保 Block 内线程完成前面的写入后，再读取共享数据
float value = cache[threadIdx.x];
```

`__syncthreads()` 是 Block 内的屏障同步，不是任意 Block
之间的全局同步。不同 Block 通常可以独立调度和执行，不能依靠普通的
`__syncthreads()` 互相等待。

## 5. 一次 CUDA Kernel 的执行流程

对于：

``` cpp
kernel<<<100, 256>>>();
```

可以从以下步骤理解：

1.  CPU 端代码发起 Kernel Launch。
2.  CUDA Runtime/Driver 将任务提交给 GPU。
3.  Grid 中的 Block 被调度到可用 SM。
4.  每个 Block 中的线程被组织为 Warp。
5.  Warp Scheduler 选择可执行 Warp。
6.  Warp 中的线程执行指令。
7.  Block 完成后释放所占用的 SM 资源。
8.  GPU 继续调度尚未执行的 Block。

------------------------------------------------------------------------

# 三、GPU 内存体系：Register、Shared Memory、Global Memory

## 1. 为什么 GPU 需要多级内存？

GPU
计算时需要不断读取和写入数据。如果每次计算都直接访问显存，可能产生较高的访问延迟和大量数据搬运。

因此 GPU 具有多个存储层级：

-   Register（寄存器）
-   Shared Memory（共享内存）
-   L1 Cache
-   L2 Cache
-   Global Memory（全局内存，通常由显存承载）

这些存储在容量、访问延迟、作用范围和管理方式上各不相同。

## 2. Register（寄存器）

Register 是非常靠近计算执行单元的高速存储资源。

主要特点：

-   访问速度快。
-   通常由编译器为线程分配。
-   线程使用自己的寄存器。
-   总量有限。
-   每线程寄存器使用量会影响一个 SM 能够同时驻留多少线程和 Warp。

例如：

``` cpp
__global__ void add_kernel(
    const float* A,
    const float* B,
    float* C
) {
    int tid = threadIdx.x;

    float a = A[tid];
    float b = B[tid];
    float c = a + b;

    C[tid] = c;
}
```

`tid`、`a`、`b`、`c`
等局部变量在编译器分析后可能被放入寄存器，但并不是每个局部变量都必然对应一个寄存器：编译器可能优化掉变量、复用寄存器，或将部分数据放到其他位置。

### Register Spilling（寄存器溢出）

当寄存器需求超过可分配资源时，编译器可能将部分值放到 Local Memory。

CUDA 中的 Local Memory
虽然叫"局部内存"，但它通常位于设备内存体系中，并不是 SM 内部的寄存器或
Shared Memory。

Spilling 可能带来额外的内存访问，降低性能。因此需要关注 Kernel
的寄存器使用量和 Spill Loads/Stores。

## 3. Shared Memory（共享内存）

Shared Memory 是同一个 Thread Block 内线程可以共同访问的片上存储资源。

特点：

-   作用范围是同一个 Block。
-   通常由程序员显式声明和管理。
-   容量有限。
-   适合线程间共享数据和数据复用。
-   使用不当可能出现 Bank Conflict。

示例：

``` cpp
__global__ void example(const float* input, float* output) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    cache[tid] = input[tid];

    __syncthreads();

    output[tid] = cache[tid] * 2.0f;
}
```

执行逻辑：

1.  每个线程从 Global Memory 读取一个元素。
2.  将元素写入 Block 共享的 `cache`。
3.  `__syncthreads()` 确保 Block 内线程完成此前的写入。
4.  线程从 Shared Memory 读取数据并计算。

### Tiling（分块计算）

矩阵乘法：

\[ C\_{ij} = `\sum`{=tex}*{k=0}\^{K-1} A*{ik}B\_{kj} \]

如果每次计算都从 Global Memory 反复读取 A、B
的元素，会造成大量重复访存。

一种常见做法是：

1.  从 Global Memory 读取 A、B 的一小块 Tile。
2.  将 Tile 放入 Shared Memory。
3.  多个线程重复使用这块数据。
4.  完成一部分乘加运算。
5.  再加载下一块 Tile。

这就是 Tiling。它是 GEMM、矩阵乘法和许多 GPU 算子优化的基础技术。

### Shared Memory Bank Conflict

Shared Memory 被划分为多个 Bank。不同线程访问不同 Bank
时，访问通常可以并行进行；多个线程访问同一个 Bank 中不同地址时，可能发生
Bank Conflict。

某些二维数组访问模式可以通过调整数据布局来缓解冲突，例如：

``` cpp
__shared__ float data[32][33];
```

多出来的一列在某些访问模式下可以改变地址映射，减少 Bank Conflict。

这不是通用的固定写法。是否发生冲突取决于访问模式、Bank 组织和具体 GPU
架构。

## 4. Global Memory（全局内存）

Global Memory 是 GPU 线程可以访问的设备全局内存空间，通常由 GPU
显存承载。

例如 PyTorch：

``` python
x = torch.randn(1024, 1024, device="cuda")
```

Tensor 的数据通常保存在 GPU 显存中。

特点：

-   容量大。
-   GPU 上的线程可以访问。
-   相比寄存器和 Shared Memory，访问延迟通常较高。
-   具有很高的总带宽，但实际效率依赖访问模式。

### Coalesced Access（合并访存）

假设一个 Warp 有 32 个线程。

连续访问：

``` cpp
float x = data[thread_id];
```

线程访问：

``` text
Thread 0  -> data[0]
Thread 1  -> data[1]
Thread 2  -> data[2]
...
Thread 31 -> data[31]
```

这些地址连续，硬件通常可以将访问合并为较少的内存事务。

跨步访问：

``` cpp
float x = data[thread_id * 32];
```

线程访问：

``` text
Thread 0  -> data[0]
Thread 1  -> data[32]
Thread 2  -> data[64]
...
Thread 31 -> data[992]
```

地址分散，可能需要更多内存事务，降低有效带宽。

**优化 Global Memory 访问时，要关注 Warp
内线程访问地址是否连续、是否对齐，以及访问是否能够合并。**

## 5. 三种主要内存对比

  --------------------------------------------------------------------------------
  维度              Register           Shared Memory        Global Memory
  ----------------- ------------------ -------------------- ----------------------
  作用范围          线程私有           同一个 Block         整个 GPU

  典型位置          SM 寄存器文件      SM 片上资源          GPU 显存

  容量              很小               较小                 很大

  访问特征          极快               快                   延迟较高、总带宽高

  管理方式          编译器分配         程序员/编译器管理    CUDA Runtime/API
                                                            分配与管理

  主要用途          保存计算中间变量   线程协作、数据复用   模型参数、Tensor、KV
                                                            Cache 等
  --------------------------------------------------------------------------------

核心思想：**尽量减少昂贵的数据搬运，让数据在更快的存储层级中被充分复用。**

------------------------------------------------------------------------

# 四、Occupancy（占用率）

## 1. 什么是 Occupancy？

Occupancy 衡量一个 SM 上实际驻留的 Warp 数量，占该 SM 最大支持驻留 Warp
数量的比例。

\[ Occupancy = `\frac{Active\ Warps}{Maximum\ Warps}`{=tex}
`\times 100`{=tex}% \]

例如，一个 SM 最多支持驻留 64 个 Warp，当前实际驻留 32 个 Warp：

\[ Occupancy = `\frac{32}{64}`{=tex} `\times 100`{=tex}% = 50% \]

这里的 Active Warps 是驻留在 SM 上的
Warp；它们不一定每一刻都处于可执行状态。

## 2. 为什么需要 Occupancy？

GPU 通过多个 Warp 交替执行来隐藏访存和指令依赖延迟。

如果一个 SM 上可用的 Warp
太少，且它们都在等待数据或依赖结果，计算单元就可能空闲。

如果有足够多的 Warp，Scheduler 就更有机会找到可执行的 Warp。

所以较高 Occupancy 通常有助于隐藏延迟，但它不是性能的唯一决定因素。

## 3. 影响 Occupancy 的因素

主要因素：

1.  每个线程使用的 Register 数量。
2.  每个 Block 使用的 Shared Memory 数量。
3.  每个 Block 包含的线程数量。
4.  SM 的最大线程数、最大 Warp 数和最大 Block 数等硬件限制。

### 示例一：Register 限制

假设某 SM 有 65536 个 32-bit Register，每个 Block 有 256 个线程。

若每线程使用 32 个 Register：

\[ 256 `\times 32`{=tex} = 8192 \]

仅从寄存器容量考虑：

\[ 65536 / 8192 = 8 \]

若每线程使用 64 个 Register：

\[ 256 `\times 64`{=tex} = 16384 \]

仅从寄存器容量考虑：

\[ 65536 / 16384 = 4 \]

因此，寄存器使用量增加，可能减少可驻留 Block 数量。

实际硬件还存在寄存器分配粒度、其他资源限制等因素，不能只用这个除法得出最终
Occupancy。

### 示例二：Shared Memory 限制

假设某 SM 可用于某种配置的 Shared Memory 为 64 KB：

-   每个 Block 使用 16 KB，容量层面最多支持 4 个 Block。
-   每个 Block 使用 32 KB，容量层面最多支持 2 个 Block。

实际驻留数量还要受到其他硬件限制。

### 示例三：Block 大小限制

假设一个 SM 最多支持 2048 个驻留线程：

-   每个 Block 256 个线程，线程数量限制最多支持 8 个 Block。
-   每个 Block 512 个线程，线程数量限制最多支持 4 个 Block。

实际结果仍然需要综合寄存器、Shared Memory 和硬件限制计算。

## 4. Occupancy 越高越好吗？

不一定。

例如：

  指标             Kernel A   Kernel B
  -------------- ---------- ----------
  Occupancy            100%        50%
  每线程寄存器           32         64
  执行时间            10 μs       6 μs

Kernel B 的 Occupancy
更低，却可能更快。原因可能是它使用更多寄存器来保存中间数据，减少了重复访存或提高了数据复用。

因此：

**Occupancy
是性能分析指标，不是最终优化目标。最终目标是降低实际执行时间、提高有效吞吐。**

------------------------------------------------------------------------

# 五、Memory Bandwidth（显存带宽）

## 1. 什么是 Memory Bandwidth？

Memory Bandwidth 表示单位时间内能够传输的数据量。

例如，理论带宽为 3 TB/s，表示理想情况下每秒可传输约 3 TB 数据。

带宽不等于显存容量：显存容量表示可以存放多少数据，带宽表示数据传输速度。

## 2. 理论显存带宽计算

理论带宽可以近似计算为：

\[ Bandwidth = Memory Data Rate `\times `{=tex}Bus Width / 8 \]

例如：

-   显存数据传输速率：24 Gbps。
-   显存总线宽度：512 bit。

\[ Bandwidth = 24 `\times 512`{=tex} / 8 = 1536 GB/s \]

即约 1.536 TB/s。

这是理论值，实际程序通常无法持续达到理论峰值。

## 3. 理论带宽与实际带宽

假设某 GPU 理论带宽为 2 TB/s，某 Kernel 实际达到 800 GB/s：

\[ Bandwidth Utilization = `\frac{800}{2000}`{=tex} `\times 100`{=tex}%
= 40% \]

实际带宽偏低可能来自：

-   访存不连续或未合并。
-   数据量太小。
-   Kernel 启动开销占比较高。
-   访存依赖导致流水线无法充分工作。
-   内存延迟没有被足够多的 Warp 隐藏。
-   计算、访存和数据复用之间不平衡。

## 4. Bandwidth 与 Latency 的区别

  -----------------------------------------------------------------------------
  概念                    含义                     类比
  ----------------------- ------------------------ ----------------------------
  Bandwidth（带宽）       单位时间能传输多少数据   高速公路每秒能通过多少辆车

  Latency（延迟）         一次访问需要等待多久     一辆车从入口到出口需要多久
  -----------------------------------------------------------------------------

高带宽不意味着单次访问延迟一定很低。GPU
可以拥有很高的总吞吐，但一次依赖性访问仍可能需要等待。

## 5. Compute Bound 与 Memory Bound

GPU Kernel 的性能瓶颈可以粗略分为两类。

### Compute Bound（计算受限）

计算能力成为主要瓶颈。

例如大型矩阵乘法：

\[ C = A `\times `{=tex}B \]

当矩阵规模较大、数据复用充分时，可能需要大量浮点运算，Tensor Core 或
CUDA Core 的计算能力可能成为瓶颈。

### Memory Bound（内存受限）

数据传输速度成为主要瓶颈。

例如：

``` cpp
C[i] = A[i] + B[i];
```

对每个 FP32 元素：

-   读取 A：4 Bytes。
-   读取 B：4 Bytes。
-   写入 C：4 Bytes。
-   执行一次浮点加法。

忽略缓存、写分配等细节，约传输 12 Bytes，执行 1 FLOP。

算术强度约为：

\[ AI = `\frac{1}{12}`{=tex} FLOPs/Byte \]

这类算子数据搬运量相对于计算量较大，容易受到内存带宽限制。

## 6. Arithmetic Intensity（算术强度）

算术强度定义为：

\[ AI = `\frac{FLOPs}{Memory\ Bytes}`{=tex} \]

表示每传输一个 Byte 数据，完成多少次浮点运算。

对于 (N `\times `{=tex}N) 的 FP32 矩阵乘法：

\[ C = A `\times `{=tex}B \]

计算量约为：

\[ 2N\^3 FLOPs \]

如果理想情况下 A、B、C 各访问一次，数据量约为：

\[ 12N\^2 Bytes \]

则：

\[ AI `\approx `{=tex}`\frac{2N^3}{12N^2}`{=tex} = `\frac{N}{6}`{=tex}
\]

实际矩阵乘法的数据访问量取决于缓存、分块、数据复用和实现方式。这个估算用于理解：矩阵规模增加、数据复用充分时，算术强度通常会提高。

## 7. Roofline Model（屋顶线模型）

Roofline Model 用算术强度、峰值计算能力和内存带宽估算 Kernel
的性能上限：

\[ Performance `\leq`{=tex} `\min`{=tex}(PeakCompute, Bandwidth
`\times `{=tex}AI) \]

其中：

-   `PeakCompute`：GPU 峰值计算能力。
-   `Bandwidth`：可用内存带宽。
-   `AI`：算术强度。

理解方式：

-   算术强度低时，性能上限更容易受带宽限制。
-   算术强度高时，性能上限更容易受计算能力限制。

典型算子的优化方向：

  Kernel       常见优化方向
  ------------ -----------------------------------
  矩阵乘法     Tensor Core、Tiling、提高数据复用
  Vector Add   合并访存、减少额外内存访问
  LayerNorm    数据复用、算子融合
  Attention    分块计算、减少中间结果读写
  Softmax      算子融合、优化数据访问和归约

------------------------------------------------------------------------

# 六、把 GPU 架构知识联系到大模型推理

## 1. LLM 推理的两个阶段

大模型推理通常可以分为 Prefill 和 Decode 两个阶段。

### Prefill（提示词处理）

-   输入整个 Prompt。
-   并行处理多个输入 Token。
-   执行大量矩阵运算。
-   生成 KV Cache。

Prefill 通常具有较高的计算密度，在很多模型和配置下更容易表现为 Compute
Bound，但实际也可能受到内存带宽、通信或其他因素限制。

### Decode（逐 Token 生成）

-   每轮生成一个新 Token（批量推理时会同时处理多个请求的 Token）。
-   使用之前保存的 KV Cache。
-   重复执行模型计算。

在低 Batch 场景下，Decode 往往需要读取大量模型权重，而每轮参与计算的新
Token 数量相对较少，因此常见瓶颈是显存带宽。Batch Size
增大后，权重复用增加，瓶颈可能发生变化。

## 2. 为什么 Decode 容易受到显存带宽限制？

假设一个模型参数量为 70B，权重使用 FP16 存储：

\[ 70B `\times 2`{=tex} Bytes = 140GB \]

这是权重的理论存储规模，不考虑量化、分片和其他开销。

在低 Batch 场景中，每轮生成 Token
可能需要读取大量权重，但计算量相对较少。因此 GPU
可能没有充分发挥峰值计算能力，反而受到权重读取带宽限制。

实际情况还取决于 Batch Size、量化方式、并行策略、KV Cache 和模型结构。

## 3. KV Cache 为什么与显存容量和带宽有关？

自回归生成时，模型需要使用历史 Token 对应的 Key 和 Value。

如果每生成一个 Token 都重新计算全部历史 Token 的
K、V，会造成大量重复计算。因此系统会缓存历史 K、V，这就是 KV Cache。

KV Cache 大小的一个常用估算公式：

\[ Memory = 2 `\times `{=tex}L `\times `{=tex}S `\times `{=tex}H\_{kv}
`\times `{=tex}D `\times `{=tex}BytesPerElement \]

其中：

-   第一个 2：分别保存 K 和 V。
-   (L)：Transformer 层数。
-   (S)：序列长度。
-   (H\_{kv})：KV Head 数量。
-   (D)：每个 Head 的维度。
-   `BytesPerElement`：每个元素的字节数。

例子：

-   Batch Size = 1
-   层数 (L=32)
-   序列长度 (S=4096)
-   KV Heads = 8
-   Head Dimension = 128
-   FP16，每个元素 2 Bytes

\[ 2 `\times 32`{=tex} `\times 4096`{=tex} `\times 8`{=tex}
`\times 128`{=tex} `\times 2`{=tex} = 536870912 Bytes \]

约为 512 MiB。

这个计算假设每层 KV 都按给定维度存储，未计入对齐、块管理等额外开销。

随着并发请求和序列长度增加，KV Cache 显存需求也会增加。Decode
时还需要读取历史 KV 来进行 Attention 计算，因此 KV Cache
不仅是容量管理问题，也是带宽问题。

这与后续要学习的 vLLM PagedAttention、KV Cache Block 管理和 Continuous
Batching 密切相关。

## 4. GPU 架构概念与 vLLM 的联系

  GPU 架构知识           在 LLM 推理中的意义
  ---------------------- --------------------------------------
  SM                     GPU 计算资源分配和执行
  Warp                   CUDA Kernel 的线程执行组织
  Thread Block           Attention、矩阵计算中的线程组织
  Register               保存 Kernel 中间变量和计算状态
  Shared Memory          Attention 分块计算和数据复用
  Global Memory          存储模型权重、Tensor、KV Cache
  Occupancy              分析 SM 上 Warp 的驻留情况
  Memory Bandwidth       影响权重和 KV Cache 的读取速度
  Arithmetic Intensity   判断算子更可能是计算受限还是访存受限

------------------------------------------------------------------------

# 七、今天需要完成的代码实验

## 实验 1：查看 GPU 硬件信息

执行：

``` bash
nvidia-smi
```

观察：

-   GPU 型号。
-   显存总量和使用量。
-   GPU Utilization。
-   功耗和温度。

进一步执行：

``` bash
nvidia-smi -q
```

可以查看更多硬件信息。

如果安装了 CUDA Samples，可以运行：

``` bash
./deviceQuery
```

重点观察：

-   CUDA Capability。
-   Multiprocessor Count。
-   Maximum Threads Per Block。
-   Shared Memory Per Block。
-   Registers Per Block。

记录自己的 GPU 型号、SM 数量、计算能力、显存容量和理论带宽。

## 实验 2：比较不同 Block Size 的 Vector Add 性能

CUDA Kernel：

``` cpp
#include <cuda_runtime.h>
#include <iostream>

__global__ void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < N) {
        C[tid] = A[tid] + B[tid];
    }
}
```

分别测试：

``` cpp
block_size = 128;
block_size = 256;
block_size = 512;
block_size = 1024;
```

Grid Size 使用向上取整：

\[ GridSize = `\left`{=tex}`\lceil `{=tex}`\frac{N}{BlockSize}`{=tex}
`\right`{=tex}`\rceil`{=tex} \]

记录结果：

    Block Size      Grid Size   执行时间
  ------------ -------------- ----------
           128    ceil(N/128)       待测
           256    ceil(N/256)       待测
           512    ceil(N/512)       待测
          1024   ceil(N/1024)       待测

使用 CUDA Event 计时，不要只用普通 CPU 计时直接测量异步 Kernel
执行时间。

实验目的：

-   观察不同 Block Size 对性能的影响。
-   理解线程块组织和 GPU 调度。
-   认识到 Block Size 并非越大越好。

## 实验 3：观察 Register 和 Spill

编译时增加：

``` bash
nvcc -Xptxas -v main.cu -o main
```

观察编译器输出中的：

-   Registers Per Thread。
-   Shared Memory Usage。
-   Spill Loads。
-   Spill Stores。

进一步使用 NVIDIA Nsight Compute 分析 Kernel。

重点观察：

  指标                    观察目的
  ----------------------- ---------------------
  Achieved Occupancy      实际达到的占用率
  Theoretical Occupancy   理论占用率
  Registers Per Thread    每线程寄存器使用量
  Shared Memory           共享内存使用量
  Memory Throughput       内存吞吐量
  SM Throughput           SM 执行资源利用情况

常用工具：

-   **NVIDIA Nsight Compute**：分析单个 CUDA Kernel 的性能。
-   **NVIDIA Nsight Systems**：分析 CPU、GPU、Kernel
    和系统任务之间的整体执行过程。

------------------------------------------------------------------------

# 八、Day 6 知识总结与面试重点

## 1. 必须理解的核心概念

  知识点                 应能回答的问题
  ---------------------- --------------------------------------
  CPU vs GPU             为什么 GPU 适合大规模并行计算？
  SM                     SM 是什么？负责什么工作？
  Warp                   NVIDIA Warp 通常包含多少线程？
  Thread Block           Block 和 SM 有什么关系？
  SIMT                   什么是单指令多线程？
  Warp Divergence        为什么分支分化会影响性能？
  Register               为什么寄存器使用量影响 Occupancy？
  Shared Memory          为什么需要 Shared Memory？
  Global Memory          为什么要进行合并访存？
  Occupancy              如何计算 Occupancy？影响因素有哪些？
  Memory Bandwidth       显存带宽和显存容量有什么区别？
  Memory Bound           如何判断 Kernel 是否受访存限制？
  Arithmetic Intensity   什么是算术强度？

## 2. 面试题与参考答案

### Q1：GPU 为什么比 CPU 更适合深度学习中的矩阵计算？

GPU
有大量计算执行单元，能够并行处理大量数据。矩阵乘法具有很强的数据并行性，适合
GPU 的 SIMT 执行模型以及 Tensor Core。

### Q2：什么是 SM？一个 SM 可以同时执行多少个 Block？

SM 是 GPU
的流式多处理器，是线程块驻留和执行的硬件单元。可以同时驻留多少个
Block，取决于线程数量、寄存器、Shared Memory 和 SM 的硬件资源限制。

### Q3：什么是 Warp Divergence？

同一个 Warp
内的线程因为条件判断走不同执行路径时，可能需要分阶段执行不同分支，降低执行效率。

### Q4：Register、Shared Memory、Global Memory 有什么区别？

Register 是线程私有的高速存储；Shared Memory 是 Block
内共享的片上存储；Global Memory 是 GPU
线程可访问的设备全局内存，通常由显存承载。三者在容量、访问延迟和共享范围上不同。

### Q5：为什么 Register 使用量会影响 Occupancy？

SM 的寄存器总量有限。每个线程使用的寄存器越多，驻留在一个 SM
上的线程数量可能越少，从而限制 Active Warps 数量。

### Q6：Occupancy 越高，GPU 性能就一定越好吗？

不一定。Occupancy 是延迟隐藏能力的参考指标。过度追求 Occupancy
可能牺牲数据复用或增加重复访存。最终应关注实际 Kernel 执行时间。

### Q7：什么是 Memory Bound？

当程序性能主要受数据传输速度限制，而不是计算能力限制时，称为 Memory
Bound。

### Q8：什么是 Arithmetic Intensity？

单位内存传输字节数对应的浮点运算次数，即
FLOPs/Byte。它可以帮助判断算子更可能受到计算能力还是内存带宽限制。

### Q9：为什么 LLM Decode 阶段容易受到显存带宽限制？

低 Batch 场景下，每生成一个 Token
往往需要读取大量模型权重，同时还需要读取历史 KV Cache，而每轮计算的
Token 数量相对较少，因此容易出现显存带宽瓶颈。

------------------------------------------------------------------------

# 九、CUDA 补充知识：语言与硬件要求

## 1. CUDA 程序都是 C++ 写的吗？

不是。最主流的底层开发方式是 **CUDA C++**，但 CUDA
生态中还存在其他编程方式。

  开发方式           说明
  ------------------ ---------------------------------------
  CUDA C++           最主流的 CUDA 底层开发方式
  CUDA Fortran       使用 Fortran 编写 GPU 程序
  Python + CUDA 库   通过 PyTorch、CuPy 等调用 GPU 能力
  Triton             使用 Python 风格的语言编写 GPU Kernel
  PTX                NVIDIA GPU 的低层虚拟指令集

CUDA C++ 可以理解为：在 C++ 基础上加入 CUDA
的函数修饰符、线程索引、Kernel 启动语法、内存管理和同步 API 等。

## 2. Host Code 与 Device Code

一个 CUDA C++ 程序通常同时包含 CPU 端代码和 GPU 端代码。

示例：

``` cpp
#include <iostream>
#include <cuda_runtime.h>

// GPU Kernel：在 GPU 上执行
__global__ void hello() {
    printf("Hello from GPU! thread=%d\n", threadIdx.x);
}

int main() {
    // CPU 端代码：启动 GPU Kernel
    hello<<<1, 4>>>();

    // 等待 GPU 执行完成
    cudaDeviceSynchronize();

    return 0;
}
```

概念：

-   **Host**：CPU 及其执行环境。
-   **Device**：GPU 及其执行环境。
-   `__global__`：声明一个可以从 Host 端启动、在 Device 端执行的
    Kernel。
-   `threadIdx.x`：当前线程在 Block 内的线程索引。
-   `hello<<<1, 4>>>()`：启动 1 个 Block，每个 Block 4 个线程。
-   `cudaDeviceSynchronize()`：等待此前提交到该 Device
    的工作完成，并检查同步阶段的错误。

实际工程代码还应检查 Kernel Launch 错误和 CUDA API 返回值。

## 3. 运行 CUDA 程序需要 GPU 吗？

需要区分编写、编译和执行：

  操作                       是否需要 NVIDIA CUDA GPU
  -------------------------- ------------------------------
  编写 CUDA C++ 代码         不需要
  使用 nvcc 编译 CUDA 程序   通常不需要
  实际执行 CUDA Kernel       需要 CUDA-capable NVIDIA GPU

没有 GPU 的机器可以编写代码，也通常可以使用 CUDA Toolkit 中的 `nvcc`
编译程序，但无法在本机实际执行 GPU Kernel。

如果没有本地 GPU，可以使用云 GPU 服务器。

CUDA 主要面向 NVIDIA GPU。AMD GPU 通常使用 HIP/ROCm 等技术栈，不能把
CUDA Kernel 直接当作原生 AMD GPU 程序执行。

## 4. CUDA 程序运行的基本环境

实际执行 CUDA 程序，通常需要：

1.  支持 CUDA 的 NVIDIA GPU。
2.  与 GPU 和 CUDA 软件栈兼容的 NVIDIA Driver。
3.  编译时需要 CUDA Toolkit（例如使用 `nvcc`）。
4.  运行时需要匹配的 CUDA Runtime 及相关依赖。

注意：CUDA Toolkit 的版本、驱动版本和 PyTorch 所使用的 CUDA Runtime
版本不是同一个概念。安装和排查环境时，需要分别确认。

------------------------------------------------------------------------

# 十、Day 6 学习成果检查

建议今天结束前完成以下任务：

-   [ ] 能画出 GPU 的 Grid、Block、Warp、Thread 组织关系。
-   [ ] 能解释 SM 的组成和作用。
-   [ ] 能解释 SIMT 和 Warp Divergence。
-   [ ] 能解释 Register、Shared Memory、Global Memory 的区别。
-   [ ] 能解释 Coalesced Memory Access。
-   [ ] 能理解 Occupancy 的计算方式及影响因素。
-   [ ] 能区分 Memory Bandwidth 和 Memory Latency。
-   [ ] 能解释 Compute Bound 和 Memory Bound。
-   [ ] 能理解 Prefill 和 Decode 的性能瓶颈差异。
-   [ ] 能解释 CUDA Host Code 和 Device Code。
-   [ ] 能说明 CUDA 编译与执行的硬件要求。
-   [ ] 完成至少一个 Block Size 性能对比实验。

------------------------------------------------------------------------

## Day 6 最重要的结论

AI Infra 不只是把模型放到 GPU 上运行。要理解 GPU
的计算资源、存储资源和数据传输机制，再通过算子优化、内存管理和并行调度，让
GPU 尽可能高效地工作。

今天尤其要记住：

1.  **执行模型：** Grid、Block、Warp、Thread，以及 SM 的职责。
2.  **内存层级：** Register、Shared Memory、Global Memory
    的区别和数据复用。
3.  **并行效率：** Occupancy 有助于隐藏延迟，但不是越高越好。
4.  **性能瓶颈：** 区分 Compute Bound 和 Memory Bound，理解算术强度与
    Roofline Model。
5.  **推理联系：** Prefill 常见计算密集特征，Decode 在低 Batch
    场景下常见带宽瓶颈；KV Cache 同时涉及显存容量和带宽。

后续学习顺序建议：

-   **Day 7：CUDA 编程基础**------Kernel、线程索引、Grid/Block
    配置、内存拷贝、同步机制。
-   **Day 8：CUDA 性能优化**------Memory Coalescing、Shared Memory
    Tiling、Bank Conflict、Occupancy 优化。
-   **Day 9：GPU 算子优化实践**------实现 Vector
    Add、Reduction、Softmax、LayerNorm。
-   **Day 10：GPU Profiling**------学习 Nsight Systems 和 Nsight
    Compute，分析 Kernel 性能瓶颈。
