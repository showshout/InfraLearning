# Day 4：Linux 操作系统与性能分析

> AI Infra / 大模型推理 Infra 实习备战学习笔记  
> 环境：Linux（以 x86-64 为例）、C++17、GCC；基础实验无需 GPU。  
> 学习目标：理解程序在 CPU 与操作系统中的运行机制，能够使用工具测量、定位并验证性能瓶颈。

## 目录

- [1. 进程、线程与上下文切换](#1-进程线程与上下文切换)
- [2. 虚拟内存与 Page Fault](#2-虚拟内存与-page-fault)
- [3. CPU Cache](#3-cpu-cache)
- [4. 系统调用](#4-系统调用)
- [5. Linux 性能分析工具](#5-linux-性能分析工具)
- [6. AI Infra 性能排查实战](#6-ai-infra-性能排查实战)
- [7. 今日实验计划](#7-今日实验计划)
- [8. 面试自测](#8-面试自测)
- [9. 知识总结](#9-知识总结)

---

## 1. 进程、线程与上下文切换

### 1.1 进程（Process）

进程是正在运行的程序的实例，也是操作系统资源分配和隔离的基本单位。例如执行 `python inference.py` 时，Shell 通常创建一个进程来运行 Python。

进程通常拥有独立的虚拟地址空间、代码段、数据段、堆、文件描述符表、进程 ID（PID）、信号处理配置，以及一个或多个线程。

```text
进程 A                          进程 B
+-------------------+           +-------------------+
| 代码段 / 数据段    |           | 代码段 / 数据段    |
| Heap / 线程栈      |           | Heap / 线程栈      |
| 文件描述符表       |           | 文件描述符表       |
+-------------------+           +-------------------+
         |                               |
         +--------- Linux Kernel --------+
```

不同进程中的相同虚拟地址通常不对应同一物理地址。进程之间具有地址空间隔离，但也可以通过共享内存、文件映射等方式共享物理页面。

| 常见接口 | 作用 |
|---|---|
| `fork()` | 创建子进程 |
| `exec()` 系列 | 将当前进程的程序映像替换为另一个程序 |
| `wait()` / `waitpid()` | 等待子进程状态变化并回收已退出的子进程 |
| `getpid()` | 获取当前进程 PID |
| `getppid()` | 获取父进程 PID |

**实验：进程之间变量隔离（process.cpp）**

```cpp
#include <iostream>
#include <unistd.h>
#include <sys/wait.h>
using namespace std;

int main() {
    int value = 100;
    pid_t pid = fork();
    if (pid < 0) return 1;
    if (pid == 0) {
        value = 200;
        cout << "Child PID: " << getpid()
             << ", value: " << value << endl;
    } else {
        waitpid(pid, nullptr, 0);
        cout << "Parent PID: " << getpid()
             << ", value: " << value << endl;
    }
    return 0;
}
```

```bash
g++ process.cpp -o process
./process
```

示例结果：子进程的 value 为 200，父进程仍为 100。

`fork()` 通常使用 Copy-on-Write（COW，写时复制）：父子进程起初可以共享私有内存的物理页面，某一方写入时才为需要复制的页面建立独立副本。因此 fork 不意味着立即复制全部物理内存。

### 1.2 线程（Thread）

线程是进程内部的执行单元，也是 Linux CPU 调度的基本单位。同进程的多个线程共享资源，同时各自保留独立执行状态。

```text
+------------------------- 一个进程 -------------------------+
| 线程 A                 线程 B                 线程 C       |
| PC / 寄存器 / 栈        PC / 寄存器 / 栈        PC / 寄存器 / 栈 |
|       |                   |                     |          |
|       +-------------------+---------------------+          |
|         共享代码段、数据段、堆、文件描述符、地址空间         |
+-----------------------------------------------------------+
```

独立资源：程序计数器（PC）、寄存器状态、栈指针、线程栈、线程 ID、线程局部存储（TLS）。线程栈虽然逻辑独立，仍处于同一个进程地址空间，并不具备进程级别的天然访问隔离。

**实验：线程共享变量（thread.cpp）**

```cpp
#include <iostream>
#include <thread>
using namespace std;

int value = 100;
void worker() { value = 200; }

int main() {
    thread t(worker);
    t.join();
    cout << value << endl;
    return 0;
}
```

```bash
g++ thread.cpp -o thread -pthread
./thread
```

输出 200。`join()` 保证工作线程结束后主线程才读取该变量。如果多个线程无同步地同时读写同一变量，就可能发生数据竞争；这也是 mutex、atomic 和线程安全队列的用途。

### 1.3 进程与线程对比

| 对比 | 进程 | 同进程中的线程 |
|---|---|---|
| 地址空间 | 通常独立 | 共享 |
| 资源隔离 | 较强 | 较弱 |
| 创建及切换成本 | 通常较高 | 通常较低 |
| 通信 | IPC、Socket、共享内存等 | 共享变量、队列等 |
| 故障影响 | 通常局限于当前进程 | 可能导致整个进程崩溃 |
| 典型用途 | 服务隔离、GPU Worker | 线程池、并行计算 |

Linux 中进程和线程均可由 `task_struct` 表示，重要区别在于创建时共享了哪些资源。

### 1.4 并发与并行

- 并发（Concurrency）：多个任务在同一时间段内交替或重叠推进。
- 并行（Parallelism）：多个任务在同一时刻真正同时执行。

```text
单逻辑 CPU 并发： A | B | A | B | A | B  --> 时间
多逻辑 CPU 并行： CPU 0: A | A | A | A
                  CPU 1: B | B | B | B  --> 时间
```

### 1.5 上下文切换（Context Switch）

当 CPU 从线程 A 切换到线程 B 时，需要保存 A 的执行状态，恢复 B 的执行状态。主要涉及 PC、寄存器、栈指针、CPU 状态，以及必要时的地址空间切换。

```text
线程 A 运行 -> 保存 A 上下文 -> 调度器选择 B
           -> 恢复 B 上下文 -> 线程 B 运行
```

常见触发条件：时间片或调度策略导致抢占、I/O 阻塞、锁竞争、sleep、条件变量等待、更高优先级任务就绪。

- 主动（voluntary）上下文切换：任务阻塞、主动等待等。
- 非主动（involuntary）上下文切换：任务被调度器抢占等。
- 直接开销：保存/恢复状态、调度器执行、必要的地址空间切换。
- 间接开销：缓存局部性下降、TLB 命中率下降、跨核心迁移等。

上下文切换不一定清空 Cache 或所有 TLB。同进程线程共享地址空间，因此切换通常比跨进程切换成本低，但实际开销与架构、调度和工作集有关。

如果 16 个逻辑 CPU 上有 1000 个持续计算的线程，线程会争抢 CPU，产生调度、Cache 和锁竞争开销，吞吐量不一定提高。线程池可以控制并发数量、复用线程。

观察上下文切换：

```bash
# PID 替换为自己的进程 ID
PID=12345
grep ctxt_switches /proc/$PID/status
perf stat -e context-switches,cpu-migrations -- ./thread
# 若安装了 sysstat
pidstat -w -t -p "$PID" 1
```

### 1.6 AI Infra 应用：vLLM V1

典型多 GPU 推理架构示意（具体进程布局取决于版本、执行后端与并行配置）：

```text
客户端 HTTP 请求
       |
API Server：网络请求、输入处理、流式响应
       | IPC
Engine Core：调度、KV Cache 管理、组织模型执行
       |
       +--- GPU Worker 0：GPU 0 模型执行
       +--- GPU Worker 1：GPU 1 模型执行
```

CPU 侧调度线程若频繁被抢占、阻塞或争抢锁，GPU 可能因任务提交不及时而空闲。因此推理优化不仅需要关注 CUDA Kernel，也需要关注 CPU 侧执行效率。

---

## 2. 虚拟内存与 Page Fault

### 2.1 虚拟内存（Virtual Memory）

程序使用虚拟地址，CPU 硬件与操作系统负责虚拟地址到物理地址的映射。例如 `new int(100)` 返回的指针在常见 Linux 用户程序中就是虚拟地址。

虚拟内存提供：地址空间隔离、访问权限控制、连续虚拟地址映射到离散物理页、按需分配、共享内存和写时复制等能力。

```text
进程 A 虚拟页       物理页框        进程 B 虚拟页
A0 ---------------> P3
A1 ---------------> P7 <--------------- B2（共享页）
A2 ---------------> P1
                    P5 <--------------- B0
A3（未映射）         P2 <--------------- B1
```

虚拟内存并不等于 Swap；即使关闭 Swap，系统仍使用虚拟内存。

### 2.2 Page、Page Table

操作系统以页为粒度管理地址映射。常见 x86-64 Linux 普通页为 4 KiB，也支持 2 MiB、1 GiB 等大页（依硬件和系统配置而定）。

```bash
getconf PAGE_SIZE
cat /proc/meminfo | grep -i huge
```

页表保存虚拟页到物理页框的映射以及访问权限等信息。对于 4 KiB 页面，4096 = 2^12，因此低 12 位是页内偏移。

```text
虚拟地址 = [ 虚拟页号 VPN | 页内偏移 offset ]
                    |                |
                 页表转换            不变
                    v                v
物理地址 = [ 物理页框 PFN | 页内偏移 offset ]
```

例如虚拟地址 `0x12345ABC`，VPN 为 `0x12345`，偏移为 `0xABC`。若 VPN 映射到 PFN `0x67890`，物理地址为 `0x67890ABC`。

现实中 Linux 使用多级页表，以减少为稀疏虚拟地址空间建立完整页表的内存开销。

### 2.3 MMU 和 TLB

- MMU（Memory Management Unit）：CPU 中负责地址转换和访问权限检查的硬件机制。
- TLB（Translation Lookaside Buffer）：缓存近期的地址转换结果，避免每次访存都遍历页表。

```text
CPU 虚拟地址 -> 查询 TLB
    | 命中                  | 未命中
    v                       v
获得物理地址             遍历页表（x86 通常由硬件完成）
    ^                       | 有效映射 -> 更新 TLB
    +-----------------------+
                            | 缺失映射或权限异常
                            v
                         Page Fault -> 内核处理
```

TLB Miss 不等于 Page Fault。TLB Miss 可以在页表映射有效时通过页表遍历解决，不必进入内核。CPU Cache 缓存数据或指令，而 TLB 缓存地址转换信息。

### 2.4 Page Fault（缺页异常）

当 CPU 访问虚拟地址发现页面映射缺失或权限不满足要求时，会触发缺页异常，进入内核处理。Page Fault 并不一定是程序错误。

| 类型 | 含义 | 常见场景 |
|---|---|---|
| Minor Page Fault | 不需要读取后备存储中的页面内容 | 匿名页首次写入、COW、文件页已在 Page Cache 中 |
| Major Page Fault | 需要相关存储 I/O 获得页面内容 | 未缓存文件页、Swap 恢复 |
| 无法合法处理的访问异常 | 内核不能修复，通常发送 SIGSEGV（某些映射错误也可能 SIGBUS） | 空指针、非法权限访问 |

Major Fault 通常比 Minor Fault 昂贵。非法访问并不是与 minor/major 完全并列的 Linux 缺页统计类别，此处只是按处理结果帮助理解。

**Demand Paging（按需分页）**：`new char[1UL << 30]` 可能只先申请虚拟地址空间，而在首次写入相应页面时才分配物理内存。具体行为依赖分配器、内核、预触页和内存策略。

### 2.5 实验：观察 Page Fault（page_fault.cpp）

```cpp
#include <iostream>
#include <chrono>
#include <cstdio>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
using namespace std;

void printFaults() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    cout << "Minor faults: " << usage.ru_minflt
         << ", Major faults: " << usage.ru_majflt << endl;
}

int main() {
    const size_t size = 256UL * 1024 * 1024;
    const long pageSize = sysconf(_SC_PAGESIZE);
    if (pageSize <= 0) return 1;
    void* addr = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (addr == MAP_FAILED) { perror("mmap"); return 1; }
    volatile char* p = static_cast<volatile char*>(addr);
    cout << "After mmap:" << endl;
    printFaults();
    cout << "PID: " << getpid() << endl;
    sleep(5);
    for (int pass = 1; pass <= 2; ++pass) {
        auto start = chrono::steady_clock::now();
        for (size_t i = 0; i < size; i += pageSize) p[i] = pass;
        auto end = chrono::steady_clock::now();
        cout << "After write " << pass << ":" << endl;
        printFaults();
        cout << "Time: " << chrono::duration<double, milli>(end-start).count()
             << " ms" << endl;
    }
    sleep(5);
    munmap(addr, size);
    return 0;
}
```

```bash
g++ page_fault.cpp -O2 -o page_fault
./page_fault
# 另一终端
watch -n 1 'ps -C page_fault -o pid,vsz,rss,comm'
```

VSZ 表示虚拟地址空间大小，RSS 表示驻留内存大小（ps 中通常以 KiB 为单位）。

| 阶段 | 新映射的虚拟空间 | 新增驻留内存（典型情况） |
|---|---:|---:|
| mmap 后 | 256 MiB | 接近 0 |
| 第一次逐页写入 | 256 MiB | 约 256 MiB |
| 第二次逐页写入 | 256 MiB | 约 256 MiB |

普通 4 KiB 页下，首次写入预计新增约 256 × 1024 × 1024 / 4096 = 65,536 次 Minor Fault；第二次通常少得多。`getrusage` 打印的是累计值，应比较前后差值。透明大页（THP）、内存压力和系统配置可能改变次数和时间。`volatile` 用于避免编译器删除实验中的写入，不代表线程同步。

### 2.6 AI Infra 应用

| 场景 | 关联 |
|---|---|
| 大模型权重加载 | mmap、文件按需加载、Page Cache |
| CPU 内存池 | 复用内存，减少分配与首次访问成本 |
| 多进程服务 | 共享内存、COW |
| CPU Offloading | CPU 内存占用和数据搬运 |
| CUDA Unified Memory | CPU/GPU 页面访问与迁移 |
| 服务预热 | 降低首次请求的内存初始化开销 |

PagedAttention 借鉴操作系统分页管理思想：

| 操作系统 | PagedAttention |
|---|---|
| 虚拟页 | 逻辑 KV Block |
| 物理页框 | 物理 KV Block |
| 页表 | Block Table |
| 物理内存 | KV Cache 存储空间 |

PagedAttention 属于推理引擎的软件层 KV Cache 管理，并不是直接利用 CPU MMU 实现 KV Cache 分页。

---

## 3. CPU Cache

### 3.1 为什么需要 Cache？

CPU 运算速度远高于主内存 DRAM 的访问速度。高速缓存通过保存近期或可能再次使用的数据，减少等待内存的开销。

```text
寄存器          最快、容量最小
  L1 Cache
    L2 Cache
      L3 Cache
        DRAM
          SSD / HDD   更慢、容量通常更大（持久化存储）
```

| 层级 | 典型延迟量级（非固定参数） | 常见容量量级 |
|---|---|---|
| 寄存器 | 约一个周期或更低 | 很小 |
| L1 | 约 3–5 周期 | 数十 KiB/核心 |
| L2 | 约 10–20 周期 | 数百 KiB 至数 MiB/核心 |
| L3 | 约 30–80 周期 | 数十至数百 MiB |
| DRAM | 约 60–150 ns | 数十 GiB 至 TiB |
| NVMe SSD | 数十至数百 μs | 数百 GB 至 TB |

实际结果由 CPU 型号、频率、NUMA 拓扑、访问模式、系统负载等决定。以上只是教学量级，不能视为服务器实测参数。

```bash
lscpu
lscpu -C
cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size
```

### 3.2 多核缓存结构

```text
Core 0                    Core 1
L1 I-Cache / L1 D-Cache   L1 I-Cache / L1 D-Cache
         L2                       L2
          +----------+------------+
                 共享 L3
                    |
                   DRAM
```

L1 I-Cache 缓存指令，L1 D-Cache 缓存数据。L1、L2 通常是核心私有，L3 通常在一组核心间共享，具体结构因 CPU 而异。

### 3.3 Cache Line

缓存以 Cache Line（缓存行）为单位管理数据，现代 x86 CPU 通常为 64 Bytes。若 int 占 4 Bytes，一个缓存行可以容纳 16 个 int。

```text
假设数组首地址 64 B 对齐：
Line 0: arr[0] ... arr[15]
Line 1: arr[16] ... arr[31]
```

访问 arr[0] 发生缓存未命中时，通常加载包含它的整个缓存行，所以随后访问相邻元素更容易命中。

### 3.4 Cache Hit / Miss

命中：数据已经位于对应层缓存。未命中：需要到其他缓存层或内存获取。L1 Miss 不等于 DRAM 访问。

- Hit Rate = Hits / (Hits + Misses)
- Miss Rate = 1 - Hit Rate

简化模型：命中总延迟 1 ns，未命中总延迟 100 ns，平均延迟 = H × 1 + (1-H) × 100 ns。

| 命中率 | 平均延迟（简化模型） |
|---:|---:|
| 90% | 10.90 ns |
| 95% | 5.95 ns |
| 98% | 2.98 ns |
| 99% | 1.99 ns |

实际 CPU 还有多级缓存、预取、乱序执行和多请求并行，不能将此模型直接用于预测真实程序耗时。

### 3.5 局部性原理（Locality）

时间局部性（Temporal Locality）：近期访问过的数据很可能再次访问，例如循环中反复累加 `sum`（也可能一直留在寄存器）。

空间局部性（Spatial Locality）：近期访问过的数据附近的地址很可能马上访问，例如顺序遍历数组。

```cpp
for (int i = 0; i < N; ++i) sum += arr[i];
```

因此，vector 顺序遍历通常比 list 更快：vector 连续存储，list 往往涉及离散节点与指针追踪。即使二者都是 O(n)，实际性能也可能有很大差别。

### 3.6 实验：按行与按列遍历矩阵（cache.cpp）

C++ 普通二维数组采用行优先存储（row-major）。例如 4×4 矩阵按行访问的线性偏移为 0,1,2,3,4,...；按列为 0,4,8,12,1,...。矩阵越大，跨行跳跃越容易损害空间局部性。

```cpp
#include <iostream>
#include <vector>
#include <chrono>
#include <string>
using namespace std;

int main(int argc, char* argv[]) {
    const int N = 8192;
    vector<int> matrix(static_cast<size_t>(N) * N, 1);
    long long sum = 0;
    string mode = argc > 1 ? argv[1] : "row";
    if (mode != "row" && mode != "col") return 1;
    auto start = chrono::steady_clock::now();
    if (mode == "row") {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                sum += matrix[static_cast<size_t>(i)*N+j];
    } else {
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                sum += matrix[static_cast<size_t>(i)*N+j];
    }
    auto end = chrono::steady_clock::now();
    cout << "Mode: " << mode << "\nSum: " << sum << '\n';
    cout << "Time: " << chrono::duration<double,milli>(end-start).count()
         << " ms\n";
    return 0;
}
```

```bash
g++ cache.cpp -O2 -o cache
./cache row
./cache col
perf stat -r 5 ./cache row
perf stat -r 5 ./cache col
```

矩阵约占 256 MiB，两个循环均为 O(N²)，结果 sum 应相同。按行通常更快，例如 40 ms 对 400 ms（仅示意，非实测）。影响因素包括 Cache Miss、TLB Miss、硬件预取、缓存组冲突、编译器向量化等；不能只凭耗时认定瓶颈。

### 3.7 缓存一致性与伪共享（False Sharing）

```cpp
#include <atomic>
using namespace std;
struct Data {
    atomic<long long> a{0};
    atomic<long long> b{0};
};
```

若两个核心分别修改 a 和 b，即使没有操作同一个变量，也可能因为二者位于同一个缓存行而发生伪共享。MESI 等一致性协议按缓存行维护一致性，两个核心反复写入会导致缓存行所有权转移或失效。

```text
Core 0: 写 a  <--- 同一缓存行所有权反复转移 --->  Core 1: 写 b
```

一种解决方案（假设缓存行 64 B）：

```cpp
struct Data {
    alignas(64) atomic<long long> a{0};
    alignas(64) atomic<long long> b{0};
};
```

可以通过对齐、填充或重新设计数据布局，减少多个核心对同一缓存行的写竞争。atomic 保证原子操作，但不能自动解决伪共享问题。

### 3.8 CPU Cache 与 AI Infra

| CPU 优化思想 | GPU / 推理中的相关思想 |
|---|---|
| 连续访存 | Coalesced Memory Access（合并访存） |
| Cache 局部性 | GPU L1/L2 Cache 局部性 |
| 分块计算 | Tiling |
| 减少 DRAM 读写 | 减少 HBM/显存读写 |
| 数据复用 | Shared Memory 与寄存器复用 |
| 内存布局优化 | Tensor Layout |

FlashAttention 通过分块和片上存储复用减少 HBM 读写。计算慢不一定是算力不足，也可能是数据搬运速度跟不上计算速度。

---

## 4. 系统调用

### 4.1 用户态与内核态

| 维度 | 用户态（User Mode） | 内核态（Kernel Mode） |
|---|---|---|
| 权限 | 受限制 | 较高 |
| 代码 | Python、C++ 应用 | 操作系统内核、驱动 |
| 硬件与内核内存访问 | 受限制 | 可以进行受控操作 |
| 故障影响 | 通常局限于进程 | 可能影响整个系统 |

系统调用（System Call）是应用向内核请求服务的受控接口。应用不能直接随意操作磁盘控制器、网络设备等硬件，而是通过内核提供的接口访问资源。

| 分类 | 常见系统调用 |
|---|---|
| 文件操作 | openat、read、write、close |
| 内存管理 | mmap、munmap、brk |
| 进程/线程管理 | clone、fork、execve |
| 网络通信 | socket、bind、accept、sendto、recvfrom |
| 事件等待 | epoll_wait |
| 同步 | futex |
| 设备控制 | ioctl |
| 时间 | nanosleep、clock_nanosleep |

### 4.2 系统调用执行过程

以 write 为例：

```cpp
#include <unistd.h>
int main() {
    const char msg[] = "Hello Linux\n";
    write(STDOUT_FILENO, msg, sizeof(msg)-1);
    return 0;
}
```

```text
用户态应用 -> libc write() 封装 -> syscall 指令（x86-64）
                                  |
                                  v
内核态：检查参数和权限 -> 执行操作 -> 返回用户态
```

系统调用与上下文切换不是一回事：前者通常涉及用户态与内核态切换；后者是 CPU 从一个线程切换到另一个线程。简单 getpid() 调用后仍可由同一线程继续执行。阻塞的 read() 则可能导致调度器切换到其他线程。

系统调用也不同于硬件中断（外部硬件事件触发）和 Page Fault（同步异常）。

### 4.3 普通函数调用与系统调用

| 函数 | 通常是否需要系统调用 |
|---|---|
| strlen、memcpy、std::sort | 不需要 |
| malloc | 视分配器状态而定 |
| printf | 视缓冲区状态而定 |
| pthread_mutex_lock | 视竞争情况而定 |
| read、write | 通常需要 |

malloc 可以从用户态分配器管理的内存中分配空间，只有在需要扩展内存等情况下才可能调用 brk 或 mmap。无竞争 mutex 也可以通过用户态原子操作完成加锁。这些都是减少内核交互的例子。

### 4.4 实验：逐字节写入与批量写入（syscall.cpp）

系统调用有进入/退出内核、参数与权限检查等额外开销。下面比较 100 万次单字节 write 和一次批量 write。使用 /dev/null 尽量排除真实磁盘 I/O 的影响。

```cpp
#include <iostream>
#include <vector>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
using namespace std;

int main() {
    const int N = 1000000;
    vector<char> buffer(N, 'a');
    int fd = open("/dev/null", O_WRONLY);
    if (fd < 0) { perror("open"); return 1; }
    auto start = chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        if (write(fd, &buffer[i], 1) != 1) { close(fd); return 1; }
    }
    auto end = chrono::steady_clock::now();
    cout << "Single-byte write: "
         << chrono::duration<double,milli>(end-start).count() << " ms\n";
    start = chrono::steady_clock::now();
    if (write(fd, buffer.data(), N) != N) { close(fd); return 1; }
    end = chrono::steady_clock::now();
    cout << "Batch write: "
         << chrono::duration<double,milli>(end-start).count() << " ms\n";
    close(fd);
    return 0;
}
```

```bash
g++ syscall.cpp -O2 -o syscall
./syscall
strace -c ./syscall
```

预期批量写入耗时明显更少。本实验主要体现系统调用路径的开销，不代表实际文件写入带宽。生产代码应处理短写、EINTR 等情况。

### 4.5 系统调用与 AI Infra

| 推理服务操作 | 可能涉及的系统调用 |
|---|---|
| HTTP 请求 | accept、recvfrom、epoll_wait |
| 权重加载 | openat、read、mmap |
| 进程间通信 | sendmsg、recvmsg、共享内存相关调用 |
| 线程同步 | futex |
| GPU 驱动交互 | ioctl、mmap 等 |
| 日志输出 | write |
| 创建 Worker | clone、execve 等 |

CUDA API 与系统调用并不一一对应：CUDA Runtime 和 Driver 可能在用户态完成部分工作，按需与内核驱动交互。

---

## 5. Linux 性能分析工具

| 工具 | 主要用途 | 典型问题 |
|---|---|---|
| top | 宏观资源监控 | 哪个进程/线程占用了 CPU 和内存？ |
| perf | 性能计数和 CPU 采样 | CPU 时间消耗在哪里？ |
| strace | 系统调用追踪 | 程序正在请求内核做什么？ |
| gdb | 程序调试 | 为什么崩溃、卡死或运行错误？ |

### 5.1 top：系统资源监控

```bash
top
# 指定进程/线程（替换 PID）
top -p 12345
top -H -p 12345
top -d 1
```

#### CPU 指标

| 指标 | 含义 |
|---|---|
| us | 用户态 CPU 时间比例 |
| sy | 内核态 CPU 时间比例 |
| ni | 调整过 nice 值的用户任务占用比例 |
| id | 空闲时间比例 |
| wa | I/O 等待相关 CPU 时间统计 |
| hi | 硬件中断处理时间 |
| si | 软件中断处理时间 |
| st | 虚拟机被宿主机占用的 CPU 时间 |

us 高可能是应用计算较多；sy 高可能与内核操作有关；wa 高可以进一步排查 I/O，但不等于某个进程的 I/O 延迟。

默认常见统计模式下，100% 表示约占满一个逻辑 CPU；400% 表示约占满四个逻辑 CPU。因此多线程进程的 CPU 使用率可以超过 100%。

#### 内存指标

| 指标 | 含义 |
|---|---|
| VIRT | 虚拟地址空间大小 |
| RES | 当前驻留内存大小 |
| SHR | RES 中可能共享的部分 |
| %MEM | 驻留内存占系统物理内存比例 |

VIRT 大不意味着实际物理内存占用相同。RES 可能包含共享页面，不能简单累加多个进程的 RES 作为实际使用量。PSS（Proportional Set Size）将共享页按比例计入各进程，可以辅助分析。

```bash
PID=12345
cat /proc/$PID/smaps_rollup
```

#### Load Average

例如 `load average: 4.52, 3.21, 2.85` 表示过去约 1、5、15 分钟的平均负载。Linux 主要统计可运行任务和不可中断睡眠任务数量，不是 CPU 使用百分比。

对于纯 CPU 密集型任务，16 个可用逻辑 CPU 下，load 4 通常资源较充足，load 16 接近饱和，load 32 可能出现大量等待。但 I/O、CPU affinity 和容器 CPU 配额均可能改变这一解释。

#### 进程状态和快捷键

| 状态 | 含义 |
|---|---|
| R | 正在运行或等待 CPU |
| S | 可中断睡眠 |
| D | 不可中断睡眠，常见于某些 I/O 等待 |
| T | 停止或被跟踪（部分工具用 t 单独表示跟踪停止） |
| Z | 僵尸进程：退出状态尚未被父进程回收 |

| 快捷键 | 功能 |
|---|---|
| 1 | 显示各逻辑 CPU |
| H | 切换线程显示 |
| P | 按 CPU 使用率排序 |
| M | 按内存排序 |
| T | 按累计 CPU 时间排序 |
| q | 退出 |

### 5.2 perf：CPU 性能分析

perf 使用 CPU PMU（Performance Monitoring Unit）和内核软件事件统计 cycles、instructions、cache miss、branch miss、上下文切换、缺页异常等信息。

Ubuntu 常见安装方式（自定义内核或其他发行版可能不同）：

```bash
perf --version
# 若没有安装且有管理员授权
sudo apt install linux-tools-common linux-tools-$(uname -r)
perf list
```

#### perf stat：整体统计

```bash
perf stat ./cache row
```

示例输出（教学数据）：

```text
120.00 msec    task-clock
8              context-switches
2              cpu-migrations
65820          page-faults
360000000      cycles
720000000      instructions  # 2.00 insn per cycle
30000000       cache-references
3000000        cache-misses  # 10.00% of all cache refs
0.125 seconds  time elapsed
```

| 指标 | 含义 |
|---|---|
| task-clock | 任务累计 CPU 执行时间 |
| context-switches | 上下文切换次数 |
| cpu-migrations | CPU 迁移次数 |
| page-faults | 缺页异常次数 |
| cycles | CPU 周期计数 |
| instructions | 退休指令数 |
| cache-references | 硬件定义的缓存访问相关事件 |
| cache-misses | 硬件定义的缓存未命中相关事件 |
| time elapsed | 实际经过的墙钟时间 |

IPC（Instructions Per Cycle）= instructions / cycles。例如 720000000 / 360000000 = 2。IPC 低可能与 Cache Miss、数据依赖、分支预测失败、执行单元竞争等有关。不能脱离工作负载、硬件和实际耗时来判断 IPC 高低。这里 IPC 是每周期指令数，不是进程间通信（Inter-Process Communication）。

验证 Cache 实验：

```bash
perf stat -e cycles,instructions,cache-references,cache-misses ./cache row
perf stat -e cycles,instructions,cache-references,cache-misses ./cache col
perf stat -e dTLB-loads,dTLB-load-misses ./cache row
perf stat -e dTLB-loads,dTLB-load-misses ./cache col
perf stat -r 5 ./cache row
perf stat -r 5 ./cache col
```

关注耗时、IPC、Cache Miss、TLB Miss 的变化。通用 Cache 事件在不同 CPU 上的含义可能不同，部分事件可能不支持。perf stat 默认统计整个程序，包含矩阵初始化；严格微基准需要进一步控制统计区间。建议在系统负载较稳定时交替运行两种模式，记录多次结果。

#### perf record / report：热点采样

```bash
g++ cache.cpp -O2 -g -fno-omit-frame-pointer -o cache
perf record -F 99 -g -- ./cache col
perf report
# 文本输出（便于保留实验结果）
perf report --stdio
```

`-F 99`：请求约 99 Hz 采样频率；`-g`：记录调用栈；`-fno-omit-frame-pointer`：编译时保留帧指针，便于回溯。通常生成 perf.data。

perf stat 告诉你整体性能指标；perf record/report 帮助定位 CPU 热点。示例：假如某推理服务中 scheduler 占 36%、tokenizer 占 25%、memcpy 占 18%，应针对占比及业务路径检查计算、调度或重复数据复制等问题。这些仅为虚构函数类别和数据，并非 vLLM 实测。采样热点不能直接等同于端到端请求延迟贡献。

#### perf top 与正在运行的服务

```bash
perf top
perf top -p 12345
perf record -F 99 -g -p 12345 -- sleep 10
perf report
```

#### 火焰图（Flame Graph）

火焰图用宽度体现栈样本数量，纵轴表示调用栈深度，横轴不是时间顺序。下面仅为结构示意：

```text
| malloc    |
| alloc     | update | memcpy     | poll   |
| schedule           | execute    | recv   | send |
| engine_loop                     | network_loop  |
| main                                            |
```

通常通过 perf script 导出样本，再使用 FlameGraph 等工具生成 SVG。现阶段优先熟练掌握 stat、record、report。

### 5.3 strace：系统调用追踪

```bash
sudo apt install strace  # Ubuntu/Debian，有管理员授权时
strace ls
```

示例：

```text
execve("/usr/bin/ls", ["ls"], ...) = 0
brk(NULL) = 0x...
mmap(NULL, 8192, ...) = 0x...
openat(AT_FDCWD, "/etc/ld.so.cache", ...) = 3
read(3, ..., 832) = 832
close(3) = 0
write(1, "...", 128) = 128
exit_group(0) = ?
```

可以观察调用参数、返回值、错误（如 ENOENT）和调用时间。

```bash
# 汇总调用次数、失败数与耗时
strace -c ./syscall
# 每次调用耗时（秒）
strace -T ./program
# 过滤调用
strace -e trace=brk,mmap,munmap ./page_fault
strace -e trace=openat,read,write,close ./program
strace -f -e trace=futex ./thread_pool
strace -e trace=network ./program
# 跟踪自己的运行中进程
strace -p 12345
strace -f -T -p 12345
# 保存日志
strace -f -tt -T -o trace.log ./program
```

例如 `futex(...) = 0 <0.125000>` 表示该调用经过约 125 ms，可能包含同步等待。`-f` 跟踪新创建的子进程/线程，并在附加进程时跟踪其线程；`-tt` 打印时间戳；`-o` 输出文件。`-c` 默认时间统计与 `-T` 的墙钟耗时口径不同，不应混淆。

strace 会引入额外开销，特别是高频系统调用，因此不能把追踪期间的耗时当作真实生产性能。前面的 syscall 实验有约 100 万次 write，建议使用 `-c`，避免输出百万行。

#### futex 与线程同步

```text
mutex.lock()
    |
用户态原子操作尝试获取锁
    | 成功                    | 竞争
    v                         v
Fast Path（无系统调用）     Slow Path（可能自旋或 futex 等待）
                              |
                           内核阻塞 / 唤醒
                              |
                           重新尝试获取锁
```

Linux 常见 mutex 和 condition_variable 实现依赖 futex 完成部分慢路径等待、唤醒。无竞争 mutex 不一定触发系统调用；高竞争则可能引发大量 futex 调用和上下文切换。单凭 futex 调用次数不能断定死锁。

### 5.4 gdb：GNU Debugger

用于查看程序运行状态、调用栈、变量、内存和线程，分析崩溃与死锁，而不是主要的性能统计工具。

```bash
sudo apt install gdb  # Ubuntu/Debian，有管理员授权时
g++ main.cpp -g -O0 -o main
gdb ./main
```

调试阶段建议 -O0 -g；性能测量通常使用 -O2 / -O3。优化后的程序也可以用 -g 保留调试信息，但变量可能被优化掉。

| GDB 命令 | 作用 |
|---|---|
| run / r | 运行 |
| break main / b main | 设置断点 |
| break main.cpp:20 | 指定行断点 |
| next / n | 单步，不进入函数 |
| step / s | 单步，进入函数 |
| continue / c | 继续 |
| finish | 执行到当前函数返回 |
| print x / p x | 查看变量 |
| p &x | 查看变量地址 |
| info locals | 查看局部变量 |
| backtrace / bt | 查看调用栈 |
| info threads | 查看线程 |
| thread 2 | 切换到 GDB 编号为 2 的线程 |
| thread apply all bt | 查看全部线程调用栈 |
| x/16xb ptr | 查看 ptr 开始的 16 个字节 |
| quit / q | 退出 |

#### 实验：定位段错误（crash.cpp）

```cpp
#include <iostream>
using namespace std;

void process(int* p) { cout << *p << endl; }
void worker() {
    int* ptr = nullptr;
    process(ptr);
}
int main() {
    worker();
    return 0;
}
```

```bash
g++ crash.cpp -g -O0 -o crash
gdb ./crash
```

```text
(gdb) run
Program received signal SIGSEGV, Segmentation fault.
(gdb) bt
#0 process(p=0x0)
#1 worker()
#2 main()
(gdb) print p
$1 = (int *) 0x0
```

调用栈由当前函数（#0）向外层调用者展开。此处可定位到解引用空指针；它属于 C++ 未定义行为，示例是在常见 Linux 环境中预期的表现。

#### 实验：多线程死锁（deadlock.cpp）

```cpp
#include <thread>
#include <mutex>
#include <chrono>
using namespace std;
mutex m1, m2;

void worker1() {
    lock_guard<mutex> lock1(m1);
    this_thread::sleep_for(chrono::milliseconds(100));
    lock_guard<mutex> lock2(m2);
}
void worker2() {
    lock_guard<mutex> lock1(m2);
    this_thread::sleep_for(chrono::milliseconds(100));
    lock_guard<mutex> lock2(m1);
}
int main() {
    thread t1(worker1), t2(worker2);
    t1.join();
    t2.join();
    return 0;
}
```

```text
线程 1 持有 m1 -> 等待 m2
线程 2 持有 m2 -> 等待 m1
                    循环等待 -> 死锁
```

```bash
g++ deadlock.cpp -g -O0 -pthread -o deadlock
gdb ./deadlock
```

在 GDB 中执行 `run`，程序卡住后按 Ctrl+C 暂停：

```text
(gdb) info threads
(gdb) thread apply all bt
```

主线程可能卡在 join()，两个工作线程分别卡在不同 mutex 的加锁路径。100 ms sleep 只是增大死锁概率，并非严格保证线程执行顺序；如未复现，可以重跑。实际内部函数名随 glibc/libstdc++ 版本而异。

修复：统一加锁顺序，或在两个线程中都使用 C++17 的 `scoped_lock lock(m1, m2);` 替代分别加锁。编译时添加 `-std=c++17`。

#### 调试正在运行的进程

```bash
gdb -p 12345
```

```text
(gdb) info threads
(gdb) thread apply all bt
(gdb) detach
(gdb) quit
```

只调试自己有权限的进程。GDB 附加通常暂停目标进程，可能影响正在运行的推理服务。

---

## 6. AI Infra 性能排查实战

### 场景：vLLM 推理吞吐量偏低，GPU 利用率低

```text
现象 -> nvidia-smi / top / ps 初步观察
          | CPU 热点    -> perf stat/record/report
          | I/O 或阻塞  -> strace
          | 崩溃或死锁  -> gdb
          | GPU / 传输  -> Nsight Systems / Nsight Compute
       -> 提出假设 -> 修改 -> 相同负载下复测
```

```bash
# 1. GPU 状态
nvidia-smi
watch -n 1 nvidia-smi
# 2. 进程与线程状态
ps -eo pid,ppid,comm,args | grep -i vllm
PID=12345  # 改成自己的目标进程
ps -T -p "$PID"
top -H -p "$PID"
# 3. CPU 指标与热点
perf stat -p "$PID" -- sleep 10
perf record -F 99 -g -p "$PID" -- sleep 10
perf report
# 4. 若怀疑阻塞或 I/O，短时追踪后 Ctrl+C
strace -f -c -p "$PID"
# 5. 若怀疑死锁（会暂停目标进程）
gdb -p "$PID"
```

GDB 中执行 `thread apply all bt`，完成后 `detach`。多进程 vLLM 需要分别关注 API Server、Engine Core 和 GPU Worker；只采样某一个 PID 不能代表整个服务。GPU 利用率低本身不证明 CPU 是瓶颈，也可能是请求量不足、batch 太小、同步等待、GPU Kernel 间隙或传输问题。后续用 Nsight Systems 观察 CPU/GPU 时间线，用 Nsight Compute 分析具体 GPU Kernel。

### 权限检查

```bash
cat /proc/sys/kernel/perf_event_paranoid
cat /proc/sys/kernel/yama/ptrace_scope
```

共享服务器若限制 perf 或 ptrace 权限，优先分析自己启动的实验程序。不要擅自修改全局安全配置；有需要时联系管理员。

---

## 7. 今日实验计划

目标用时约 5 小时（300 分钟），基础实验不需要 GPU；vLLM 观察可选用已有服务。

- [ ] 30 min：运行 fork 和 std::thread 实验，解释变量隔离与共享。
- [ ] 45 min：运行 mmap、getrusage、ps 实验，记录 Page Fault 与 RSS 变化。
- [ ] 60 min：比较矩阵行列遍历，记录耗时、IPC、Cache/TLB Miss。
- [ ] 30 min：比较单字节与批量 write，用 strace -c 核对调用次数。
- [ ] 45 min：掌握 perf stat、record、report，定位热点函数。
- [ ] 40 min：使用 gdb 定位空指针崩溃和双线程死锁。
- [ ] 30 min：观察自己的 vLLM 进程、内存和线程状态。
- [ ] 20 min：整理现象、原理、数据与优化建议。

推荐目录：

```text
InfraLearning/
└── day04_linux/
    ├── process.cpp
    ├── thread.cpp
    ├── page_fault.cpp
    ├── cache.cpp
    ├── syscall.cpp
    ├── crash.cpp
    ├── deadlock.cpp
    ├── results/
    │   ├── cache_row.txt
    │   ├── cache_col.txt
    │   ├── page_fault.txt
    │   └── syscall.txt
    └── README.md
```

实验结果记录模板（请填写实测数据）：

| 实验 | 对照组 | 实验组 | 指标 | 实测数据 | 现象与解释 |
|---|---|---|---|---|---|
| Page Fault | 第一次写 | 第二次写 | 耗时、Minor Fault 增量、RSS | 待填写 | 待分析 |
| Cache | 按行 | 按列 | 耗时、IPC、Cache/TLB Miss | 待填写 | 待分析 |
| 系统调用 | 单字节 | 批量 | 耗时、write 次数 | 待填写 | 待分析 |

优先完成 Page Fault、Cache 行列遍历和 perf 三项实验。

---

## 8. 面试自测

建议先自己口述答案，再查看参考答案。

### 1. 进程和线程有什么区别？

进程是资源分配和隔离的基本单位，线程是 CPU 调度的基本单位。同进程线程共享地址空间等资源，但拥有独立的栈和寄存器状态。

### 2. 线程切换为什么通常比进程切换开销小？

同进程线程共享地址空间，通常无需切换到另一套页表，地址转换和缓存局部性损失可能更小。但不是绝对规律。

### 3. 上下文切换一定会清空 Cache 吗？

不会。新任务访问不同的数据可能逐渐替换原有缓存，造成间接性能损失。

### 4. 为什么需要虚拟内存？

实现地址空间隔离、地址转换、权限控制、按需分配、共享内存等功能。

### 5. malloc 申请 1 GB 内存会立即占用 1 GB 物理内存吗？

不一定。Linux 常见的按需分页机制允许在首次访问时再分配相应物理页面，具体依赖分配器和系统策略。

### 6. Minor Page Fault 与 Major Page Fault 的区别？

Minor 不需要读取后备存储中的页面内容；Major 需要相关存储 I/O，通常耗时更长。

### 7. TLB Miss 和 Page Fault 是一回事吗？

不是。TLB Miss 可以通过遍历有效页表解决，Page Fault 则需要内核处理映射缺失或权限异常等情况。

### 8. 为什么 vector 顺序遍历通常比 list 快？

vector 使用连续内存，具有更好的空间局部性和硬件预取效果；list 往往涉及离散节点和指针追踪。

### 9. 什么是伪共享？如何解决？

多个核心修改同一缓存行的不同变量，导致缓存一致性通信开销。可通过对齐、填充或调整布局降低影响。

### 10. 系统调用一定发生上下文切换吗？

不一定。系统调用涉及权限态转换，只有阻塞、抢占或其他调度条件满足时才可能切换线程。

### 11. 为什么无竞争 mutex 可能不需要系统调用？

可以通过用户态原子操作完成加锁；发生竞争时可能进入 futex 等内核等待机制。

### 12. 如何定位 C++ 多线程死锁？

使用 GDB 查看全部线程调用栈，结合锁持有和等待关系判断是否存在循环等待。

### 13. 如何分析 CPU 性能瓶颈？

先用 top 观察资源与线程，再用 perf stat 分析性能事件、perf record/report 定位热点。阻塞问题结合 strace 或其他调度分析工具。

### 14. PagedAttention 与操作系统分页有什么关系？

借鉴逻辑页到物理页的映射思想，通过 Block Table 管理离散 KV Cache Block，但不是 CPU MMU 分页机制。

### 15. GPU 利用率低的可能原因？

CPU 调度瓶颈、请求批量不足、传输等待、同步开销、Kernel 之间的空闲等；部分内存带宽受限工作负载也可能出现低算力利用率。需要结合具体 GPU 利用率指标和 CPU/GPU profiling 判断。

---

## 9. 知识总结

| 知识模块 | 核心问题 |
|---|---|
| 进程管理 | 程序如何被 CPU 调度执行？ |
| 内存管理 | 程序如何获得与访问内存？ |
| 硬件缓存 | 为什么不同访存模式有性能差异？ |
| 内核交互 | 程序如何使用系统资源？ |
| 性能分析 | 如何定位并验证性能瓶颈？ |

| 知识点 | 重要程度 | 掌握要求 |
|---|---|---|
| CPU Cache、内存局部性 | ★★★★★ | 理解原理、能实验优化 |
| 进程、线程、上下文切换 | ★★★★★ | 解释调度与开销 |
| 虚拟内存、Page Fault | ★★★★★ | 理解页表、TLB、按需分页 |
| perf | ★★★★★ | 独立分析 CPU 性能 |
| 系统调用 | ★★★★☆ | 理解用户态与内核态交互 |
| gdb | ★★★★☆ | 调试崩溃与死锁 |
| strace | ★★★★☆ | 分析系统调用与阻塞 |
| top | ★★★★☆ | 熟练查看资源与线程 |
| Linux 内核调度器、页表实现源码 | ★★☆☆☆ | 现阶段了解即可 |

**推理 Infra 性能优化思维：理解底层原理 → 发现问题 → 使用工具测量 → 定位瓶颈 → 修改代码 → 数据验证。**

这些知识会迁移到 CUDA Memory Hierarchy、Global Memory Coalescing、Shared Memory Tiling、FlashAttention 和 vLLM KV Cache 管理。

> 说明：本笔记从对话中的教学内容整理而成，交互图改为静态文本示意和表格，部分代码和表述进行了小幅修正。示例性能数据并非实验室服务器实测结果。运行结果受 CPU、Linux 内核、权限、编译器和负载影响。
