# 面试题汇总：Day 1 – Day 5

> 方向：AI Infra / 推理 Infra。本文按天汇总面试题与参考答案，覆盖 Day 1–5。下一篇见 [Day 6–10](Day6-10.md)。
>
> 使用建议：先自己口述结论，再对照细节。⭐ 为高频题，「追问」是面试官常顺着继续挖的点。

## 目录

- [Day 1：GPU 环境与性能基准](#day-1gpu-环境与性能基准)
  - Q1 驱动、CUDA Toolkit、PyTorch 版本关系 ⭐
  - Q2 `nvidia-smi` 与 PyTorch 设备数不一致的排查 ⭐
  - Q3 如何判断 CUDA 环境健康 ⭐
  - Q4 Compute Capability 及其影响 ⭐
  - Q5 GPU 矩阵乘法基准测试 ⭐
  - Q6 第一次 CUDA 调用为什么慢
  - Q7 如何解读 `nvidia-smi`
- [Day 2：C++ 内存管理](#day-2c-内存管理)
  - 指针、引用与生命周期（Q1–Q3）
  - 栈、堆与内存布局（Q4–Q5）
  - RAII（Q6–Q8）
  - 移动语义（Q9–Q12）
  - 智能指针（Q13–Q16）
  - 内存对齐与缓存局部性（Q17–Q21）
  - 内存池与工程实践（Q22–Q25）
  - 与 AI Infra 的联系（Q26–Q27）
- [Day 3：C++ 多线程与并发](#day3)
  - 一、线程与生命周期（Q1–Q3）
  - 二、同步与共享状态（Q4–Q9）
  - 三、死锁与线程池（Q10–Q13）
- [Day 4：Linux 进程与性能分析](#day4)
  - 一、调度与虚拟内存（Q1–Q7）
  - 二、缓存与系统调用（Q8–Q11）
  - 三、现场排查（Q12–Q15）
- [Day 5：C++ 工程化与 Python 接口](#day5)
  - 一、构建与链接（Q1–Q4）
  - 二、跨语言调用（Q5–Q9）
  - 三、验证与排障（Q10–Q12）
- [附录：关键数字速查](#附录关键数字速查)

---

# Day 1：GPU 环境与性能基准

## Q1. NVIDIA 驱动、CUDA Toolkit 和 PyTorch 的 CUDA 版本是什么关系？版本不匹配会怎样？⭐

**一句话**：三者是三层不同的东西。驱动是地基，Toolkit 是开发工具链，PyTorch wheel 自带 runtime；只要驱动支持的最高 CUDA 版本 ≥ 程序实际使用的 runtime 版本，就能跑。

| 组件 | 作用 | 版本查看方式 |
|---|---|---|
| NVIDIA 驱动 | 内核态驱动 + 用户态 `libcuda.so`，最终和硬件打交道 | `nvidia-smi` 右上角 |
| CUDA Toolkit | 开发工具链：`nvcc`、头文件、`libcudart`、cuBLAS 等 | `nvcc -V` |
| PyTorch wheel | 预编译二进制，自带对应版本的 CUDA runtime、cuBLAS、cuDNN | `torch.version.cuda` |

关键规则：

1. **驱动向下兼容**：`nvidia-smi` 显示的 `CUDA Version` 是驱动支持的上限，必须 ≥ 程序使用的 CUDA runtime 版本。
2. **PyTorch 的 CUDA 版本和系统 `nvcc -V` 没有强绑定**。pip 安装的 wheel 里已经打包了 runtime，不需要本机装同版本 Toolkit；只有自己编译 CUDA 扩展时，`nvcc` 版本才需要和 PyTorch 的 CUDA 版本一致。
3. CUDA 11.x 之后支持 **minor version compatibility**：同一大版本内，驱动可以跑更高 minor 的 runtime，但跨大版本不行。

版本不匹配的典型表现：

- `CUDA driver version is insufficient for CUDA runtime version`：驱动太旧。
- `import torch` 正常，但 `.cuda()` 或第一次 CUDA 调用才报错：错误被延迟到惰性初始化时抛出（`DeferredCudaCallError`）。
- 驱动太新一般没问题，**驱动旧是主要矛盾**。

本机实例：驱动 580.196.07，PyTorch 2.8.0+cu128（CUDA 12.8），驱动上限 ≥ runtime，兼容。

**追问：CUDA Toolkit 和 CUDA runtime 的区别？**
Toolkit 是编译/开发用的完整工具链；runtime 是程序运行所需的库（如 `libcudart`、cuBLAS）。PyTorch wheel 只带 runtime，不带 `nvcc`。

---

## Q2. `nvidia-smi` 能看到 8 块 GPU，但 PyTorch 只能用 7 块、初始化直接崩溃，怎么排查？⭐

**一句话**：`nvidia-smi` 走 NVML，CUDA runtime 走另一套设备枚举；容器 cgroup / `CUDA_VISIBLE_DEVICES` 会让两者看到不同的设备数。

典型报错：

```text
RuntimeError: device >= 0 && device < num_gpus INTERNAL ASSERT FAILED
CUDAContext.cpp:52: device=7, num_gpus=7
```

根因分析：

1. `nvidia-smi` 走 **NVML**（`libnvidia-ml.so`），直接和驱动通信，不需要创建 CUDA 上下文。只要 host 驱动认为有 8 块卡，它就报 8。
2. **CUDA runtime** 受 device cgroup 权限、`CUDA_VISIBLE_DEVICES` 等限制。`cuDeviceGetCount` 返回 7，说明 GPU 7 对 CUDA 不可访问（`/dev/nvidia7` 节点可能存在，但 cgroup 拒绝访问）。
3. PyTorch 2.x 的 `torch.cuda.device_count()` **优先使用 NVML 的结果**（源码中 `nvml_count < 0` 才回退到 `_cuda_getDeviceCount`），于是报 8；初始化时遍历 `range(8)`，在第 7 号设备上触发断言。

排查步骤：

```bash
nvidia-smi -L                                    # NVML 视角
ls -l /dev/nvidia*                               # 设备节点与权限
python -c "import torch; print(torch.cuda.device_count())"
python -c "import ctypes; ...; cuDeviceGetCount" # CUDA Driver API 视角
```

解决方式：

- 显式限定：`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6`，让两边看到的设备数一致。
- 根治：检查容器的 `--gpus` / `NVIDIA_VISIBLE_DEVICES` / device cgroup 配置，确认是授权 8 块还是只分配 7 块。
- `torch.cuda.is_available()` 为 `True` **不代表设备数正确**，也不代表后续初始化一定成功；分布式训练（NCCL）下同样可能越界或卡死。

**追问：为什么错误不在 `import torch` 时暴露？**
PyTorch 采用惰性 CUDA 初始化，很多错误要到第一次真正创建上下文 / 执行 kernel 时才抛出。

---

## Q3. 如何判断一个 PyTorch 的 CUDA 环境是否健康？只调 `torch.cuda.is_available()` 够吗？⭐

**一句话**：不够。`is_available()` 只说明驱动能加载、CUDA 能初始化；还要核对设备数、做真实计算并 `synchronize()`。

健康检查清单：

```python
import torch
print(torch.__version__)                 # PyTorch 版本
print(torch.version.cuda)                # wheel 编译的 CUDA 版本
print(torch.cuda.is_available())
print(torch.cuda.device_count())         # 注意 NVML 与 CUDA 可能不一致
torch.cuda.get_device_properties(0)      # 名称、显存、CC、SM 数
torch.backends.cudnn.version()           # cuDNN 是否可用

# 必须做一次真实计算，并同步
a = torch.randn(1024, 1024, device="cuda")
(a @ a).sum().item()
torch.cuda.synchronize()
```

要点：

- **必须做真实计算**：编译/加载正常、直到 kernel 执行才报错的情况很常见（设备越界、kernel image 与架构不匹配等）。
- **必须 `synchronize()`**：CUDA kernel 异步提交，不同步时错误可能延迟到进程退出才暴露。
- 显存用 `torch.cuda.mem_get_info()` 看真实空闲显存，不要只看 `nvidia-smi`（后者包含其他进程和上下文开销）。
- 多卡环境核对 `CUDA_VISIBLE_DEVICES` 与框架报告的卡数是否一致。

---

## Q4. Compute Capability（计算能力）是什么？对日常开发和部署有什么影响？⭐

**一句话**：CC 是 NVIDIA GPU 的架构版本号（`major.minor`），决定支持哪些指令、特性以及编译目标。

| GPU | 架构 | CC |
|---|---|---|
| V100 | Volta | 7.0 |
| A100 | Ampere | 8.0 |
| H100 | Hopper | 9.0 |
| RTX 4090 | Ada Lovelace | 8.9 |

本机 A100-SXM4-80GB 为 CC 8.0，108 个 SM。

实际影响：

1. **编译目标**：CUDA 代码按 `sm_XX` 编译（如 `-gencode arch=compute_80,code=sm_80`），PyTorch 扩展用 `TORCH_CUDA_ARCH_LIST` 控制。跑在更新的卡上可依赖内嵌 PTX 做 JIT 前向兼容（首次启动变慢）；既无 PTX 也无 SASS 时报 `no kernel image is available for execution on the device`。
2. **功能可用性**：bf16、TF32 需要 Ampere（8.0+）；FP8、TMA 需要 Hopper（9.0+）。混精度训练前必须确认 CC。
3. **性能规划**：同代卡的 SM 数、显存带宽、Tensor Core 吞吐不同，估算算力上限要看这些参数，而不是只看型号名。
4. **兼容性**：新版 CUDA 会逐步移除老架构支持（如 CUDA 12.x 不再支持 sm_50 以下）。

查看方式：`torch.cuda.get_device_properties(0)` 或 `nvidia-smi --query-gpu=compute_cap --format=csv`。

---

## Q5. 如何科学地测试 GPU 矩阵乘法性能？为什么实测 TFLOPS 远低于理论峰值？⭐

**一句话**：先 warmup，再同步计时，用 `2n³` 计算量、多迭代取平均，并明确报告「硬件 + dtype + 规模 + 计时方式」。

测量要点：

1. **计算量**：n×n 矩阵乘法为 `2·n³` FLOP，吞吐 `TFLOPS = 2n³ / 耗时 / 1e12`。
2. **必须 warmup**：首次调用包含上下文创建、cuBLAS 内核加载/自动调优、显存分配，实测会严重偏低。
3. **必须 `torch.cuda.synchronize()` 再计时**：kernel 异步执行，只测 CPU 侧提交时间会得到虚假高性能；更严谨用 `torch.cuda.Event` 记录 GPU 时间。
4. **多迭代取平均/中位数**，尺寸之间 `torch.cuda.empty_cache()`，避免互相干扰。
5. **矩阵要足够大**：小矩阵被 launch 开销和尾部效应主导。本机 FP16 实测：1024 方阵约 15 TFLOPS，8192 方阵约 98 TFLOPS。

为什么远低于理论峰值：

- A100 理论峰值约：FP32（非 Tensor Core）19.5 TFLOPS，FP16 Tensor Core 312 TFLOPS。本机实测 FP32 约 7.8、FP16 约 98 TFLOPS，只有峰值的 30–40%。
- 常见原因：
  1. **TF32 默认关闭**：PyTorch 2.x 中 `torch.backends.cuda.matmul.allow_tf32 = False`，FP32 GEMM 走 CUDA Core 而非 Tensor Core。
  2. **共享 GPU / 环境噪音**：其他进程占用显存和 SM，以及未锁频、电源/温度降频。
  3. **GEMM 效率**：cuBLAS 对大块方阵通常能到 80%+ 峰值，远低说明并行不充分或受内存带宽限制。
  4. **数据搬运与同步开销**：规模不够大时占比不可忽略。

结论：基准测试必须报告「硬件 + 数据类型 + 矩阵规模 + 计时方式」四要素，再对照理论峰值分析差距，而不是只给一个孤立的 TFLOPS。

---

## Q6. 为什么第一次 CUDA 调用特别慢？如何避免？

**一句话**：首次调用要完成驱动初始化、上下文创建、模块加载、cuBLAS 句柄创建与内核启发式选择，甚至 PTX JIT 编译。

原因：

- CUDA context 创建（每进程/设备一次，开销可达几十到几百毫秒）。
- CUDA module / kernel image 加载。
- cuBLAS handle 初始化与 GEMM 算法选择（heuristic / autotuning）。
- 如果只有 PTX 没有对应 SASS，需要 JIT 编译（`sm_XX` 不匹配时更慢）。

实践：

- 基准测试先跑 warmup（本机 matmul 脚本 warmup=5）。
- 线上服务在启动阶段做一次 dummy 推理/计算，把初始化成本移出首请求。
- 注意惰性初始化会把错误推迟到第一次真实调用，健康检查要覆盖真实计算。

---

## Q7. 如何解读 `nvidia-smi`？GPU-Util 100% 就代表算力打满了吗？

**一句话**：`nvidia-smi` 是 NVML 视角的快照；GPU-Util 表示采样周期内有 kernel 在执行的**时间占比**，不等于 SM 占用率或算力利用率。

常看字段：

| 字段 | 含义 |
|---|---|
| Name / Memory | GPU 型号、显存总量与已用 |
| Driver Version / CUDA Version | 驱动版本、驱动支持的 CUDA 上限 |
| GPU-Util | 采样周期内至少有一个 kernel 在执行的时间占比 |
| Mem-Util | 显存控制器读写带宽占用 |
| Temp / Power / P-State | 温度、功耗、性能状态（看是否降频） |
| Processes | 各进程占用的显存 |

注意：

- GPU-Util 高只说明「有活干」，不能说明 SM occupancy 高；低也可能只是 memory-bound 或 launch-bound。
- `nvidia-smi` 的显存占用包含所有进程与上下文开销，判断本进程可用显存要用 `torch.cuda.mem_get_info()`。
- 细粒度分析要用 Nsight Systems / Nsight Compute（nsys / ncu），而不是只看 `nvidia-smi`。

---

# Day 2：C++ 内存管理

> 主线：**资源管理思维**（在哪分配、谁拥有、谁访问、何时释放）+ **性能思维**（数据怎么排、怎么访问、有没有多余拷贝、缓存是否用好）。

## 一、指针、引用与生命周期

### Q1. 指针和引用有什么区别？⭐

**一句话**：指针是保存地址的变量，可以为空、可重新指向；引用是已有对象的别名，必须绑定有效对象且不能重新绑定。

| 特性 | 指针 | 引用 |
|---|---|---|
| 必须初始化 | 否 | 是 |
| 可以为空 | 可以是 `nullptr` | 合法引用必须绑定对象/函数 |
| 可重新绑定 | 可以 | 不可以 |
| 显式解引用 | 通常需要 `*` | 不需要 |
| 指针运算 | 支持（受规则限制） | 不支持 |
| 常见用途 | 底层内存访问、可选对象、资源接口 | 参数传递、表达必需存在的对象 |

易错点：

```cpp
int a = 10, b = 20;
int& ref = a;
ref = b;   // 不是重新绑定，而是把 b 的值赋给 a
```

函数参数：

```cpp
void process(std::vector<float> data);         // 按值传递，可能整体拷贝
void inspect(const std::vector<float>& data);  // 只读，不拷贝元素
void modify(std::vector<float>& data);         // 需要修改调用方对象
```

注意：`torch::Tensor` 本身是带引用计数的句柄，按值复制句柄通常不复制底层数据；但用 `const&` 仍可避免不必要的句柄复制。

**追问 1：`const` 和指针的三种组合？**

| 写法 | 能否改目标对象 | 能否改指向 |
|---|---|---|
| `const int* p` | 否 | 是 |
| `int* const p` | 是 | 否 |
| `const int* const p` | 否 | 否 |

**追问 2：指针运算的规则？**
`p + i` 的地址是 `addr(p) + i * sizeof(T)`，按所指类型大小移动；只能在同一数组（含尾后位置）内运算，尾后指针可形成但不可解引用。

---

### Q2. 常见的内存错误有哪些？如何检测？⭐

**一句话**：悬空指针、Use After Free、Double Free、内存泄漏、缓冲区溢出；开发阶段用 AddressSanitizer 兜底。

| 错误 | 说明 |
|---|---|
| Dangling Pointer | 指针指向的对象生命周期已结束 |
| Use After Free | 释放后继续访问 |
| Double Free | 同一资源释放两次 |
| Memory Leak | 资源不可达但未释放 |
| Buffer Overflow | 越界读写 |

示例（UAF）：

```cpp
int* p = new int(10);
delete p;
std::cout << *p;   // 未定义行为
```

检测：

```bash
g++ -std=c++17 -g -O0 -fsanitize=address -fno-omit-frame-pointer \
    memory_bug.cpp -o memory_bug
./memory_bug
# ERROR: AddressSanitizer: heap-use-after-free
```

- ASan 能检测大部分 heap 错误、越界、double free 和泄漏（LeakSanitizer）。
- 「返回局部变量地址」属于 stack-use-after-return，需要对应选项/平台支持；不能只依赖工具，代码审查同样重要。
- 生产环境还可结合静态分析、Valgrind、单元测试。

---

### Q3. 对象生命周期和「内存还在」是一回事吗？异步场景有什么坑？⭐

**一句话**：不是。地址可读不代表对象仍处于生命周期内；访问生命周期已结束的对象是未定义行为。

- 局部对象在离开作用域时析构；同一作用域内，析构顺序与构造顺序相反。
- 内存被释放后，指针变量仍然保存着旧地址，但已不指向合法对象（悬空指针）。
- 返回局部变量地址是典型错误：

```cpp
int* bad() {
    int a = 10;
    return &a;   // 函数返回后 a 已销毁
}
```

- 常见错误：悬空指针、Use After Free、Double Free、泄漏、越界。

AI Infra 中的特殊性：GPU kernel 是异步执行的。Host 侧释放或复用一块设备内存时，kernel 可能还在使用它。资源释放时机必须与「实际使用完成」匹配，通常要靠 Stream 顺序、Event 或内存池的延迟回收来保证。

---

## 二、栈、堆与内存布局

### Q4. 一个进程的虚拟地址空间大致怎么布局？

从低到高（典型示意，非标准强制）：

- **Text**：机器指令。
- **Data**：已初始化的全局/静态变量。
- **BSS**：零初始化或未显式初始化的全局/静态变量。
- **Heap**：动态分配区。
- **mmap 区域**：共享库、文件映射等。
- **Stack**：函数调用栈、局部变量。

实际布局受 OS、链接器、ASLR、运行时影响，不能当成 C++ 标准的固定规定。

---

### Q5. 栈和堆有什么区别？栈一定比堆快吗？⭐

**一句话**：栈自动管理、分配释放便宜、容量有限；堆动态分配、容量大、生命周期由资源管理逻辑决定。栈的优势主要在分配/释放，不是访问速度的绝对保证。

| 特性 | 栈 | 堆 |
|---|---|---|
| 管理方式 | 通常自动 | 手动/分配器管理 |
| 分配释放 | 通常开销低 | 需要分配器管理 |
| 容量 | 相对有限 | 通常较大 |
| 生命周期 | 常与作用域相关 | 由管理逻辑决定 |
| 碎片 | 通常较少 | 可能产生 |
| 线程关系 | 每线程独立栈 | 进程内线程共享堆 |

补充：

- `ulimit -s` 常见输出 8192（KB），即约 8 MB；大局部数组可能栈溢出，应改用堆容器（如 `std::vector`）。
- 栈上指针变量 + 堆上数据是常态：`float* data = new float[n];` 指针在栈，数组在堆。
- `new[]` 必须配 `delete[]`，`new` 配 `delete`，混用是未定义行为；忘记释放会泄漏。
- 「栈一定快」是过度简化：实际访存性能取决于 Cache、数据布局、访问模式和编译器优化。

GPU 对应：`cudaMalloc` 分配设备内存，频繁申请/释放有开销，所以推理框架会用内存池/缓存分配器复用内存块。

---

## 三、RAII

### Q6. 什么是 RAII？为什么它是 C++ 资源管理的核心？⭐

**一句话**：Resource Acquisition Is Initialization——构造时获取资源，析构时释放资源，把资源生命周期绑定到对象生命周期上。

```cpp
void process() {
    float* data = new float[1024];
    if (some_error()) {
        return;             // 忘记 delete[]，泄漏
    }
    delete[] data;
}
```

问题：提前返回、抛异常都会绕过手动释放。RAII 版本：

```cpp
class Buffer {
    float* data_;
public:
    explicit Buffer(std::size_t n) : data_(new float[n]) {}
    ~Buffer() { delete[] data_; }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
```

特点：

- 正常返回、异常栈展开时，已完成构造的局部对象都会析构。
- RAII 不只管内存，也管文件句柄、互斥锁、网络连接、CUDA Stream/Event/显存。
- 典型例子：`std::lock_guard` 构造加锁、析构解锁，异常时也能释放锁。
- 析构函数不应抛异常（栈展开中再抛异常会 `std::terminate`）。

---

### Q7. 让你实现一个 RAII 的 Buffer 类，要注意什么？⭐

**一句话**：构造获取、析构释放；禁用或正确实现拷贝；需要移动时实现移动构造/赋值，并处理自赋值和 moved-from 状态。

```cpp
class Buffer {
    float* data_;
    std::size_t size_;
public:
    explicit Buffer(std::size_t n) : data_(new float[n]), size_(n) {}
    ~Buffer() { delete[] data_; }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            delete[] data_;
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
};
```

注意：

- **只 delete 拷贝、不实现移动**，类将既不能拷贝也不能移动（用 `std::move` 也走不通），要明确是否符合设计。
- 移动构造要接管指针和状态，并把源对象置为可安全析构的状态，避免重复释放。
- 更现代的做法是 **Rule of Zero**：成员用 `std::vector` / `std::string` / 智能指针，自动获得正确语义。
- 如果资源不需要复制，`Buffer buffer(1024);` 离开作用域自动释放，无需手写 `delete`。

---

### Q8. 封装一个生产级的 GPU Buffer RAII 类，还需要考虑什么？

教学版：

```cpp
class GPUBuffer {
    float* ptr_ = nullptr;
public:
    explicit GPUBuffer(std::size_t n) {
        cudaError_t err = cudaMalloc(
            reinterpret_cast<void**>(&ptr_), n * sizeof(float));
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }
    ~GPUBuffer() {
        if (ptr_) cudaFree(ptr_);
    }
    GPUBuffer(const GPUBuffer&) = delete;
    GPUBuffer& operator=(const GPUBuffer&) = delete;
    float* data() const { return ptr_; }
};
```

生产级还要考虑：

- 所有 CUDA API 的错误处理（包括 `cudaFree`）。
- 多 GPU 设备上下文（绑定正确的 device）。
- CUDA Stream 上的异步操作与释放顺序。
- 内存是否仍被 GPU 工作使用（不能一析构就回收）。
- 移动语义和所有权转移。
- 更合适的异步回收或内存池机制。

---

## 四、移动语义

### Q9. 左值、右值、右值引用分别是什么？

- 左值（lvalue）：有名字、可取地址，如变量 `a`、`b`。
- 纯右值（prvalue）：临时值，如 `10`、`a + 1`。
- 将亡值（xvalue）：`std::move(a)` 通常产生将亡值。

```cpp
int a = 10;
int& ref1 = a;     // 左值引用
int&& ref2 = 20;   // 右值引用
```

**易错点**：有名字的右值引用变量，在表达式中本身是左值。所以 `other` 在移动构造里是左值，转移其资源要显式写 `std::move(other.member)`（对内置指针直接赋值即可）。

---

### Q10. `std::move` 真的会移动数据吗？⭐

**一句话**：不会。`std::move` 只是类型转换（转成右值/将亡值），真正的资源转移发生在移动构造或移动赋值里。

```cpp
std::vector<float> a(100000000);   // 约 400 MB
std::vector<float> b = std::move(a); // 通常只转移底层存储所有权，O(1)
```

- 对默认分配器的 `std::vector`，移动后 `b.data()` 通常等于移动前 `a.data()`。
- 移动后 `a` 处于「有效但未指定状态」：可以析构、重新赋值，但不能假设它还保留原数据。
- 不是所有类型移动都便宜：没有移动操作时会退化为拷贝。

---

### Q11. 写移动构造/移动赋值要注意什么？为什么常标 `noexcept`？⭐

移动构造三件事：

1. 接管原对象的指针/句柄。
2. 接管大小等状态。
3. 把原对象置于可安全析构的状态（如指针置空），避免两个对象重复释放同一资源。

移动赋值额外注意：

- 先判断 `this != &other`，避免自赋值时释放掉自己的资源。
- 释放当前资源后再接管。
- 返回 `*this`。

为什么 `noexcept`：

- `std::vector` 扩容时，若移动可能抛异常且元素可拷贝，容器可能选择**拷贝**以满足强异常安全保证。
- 移动操作标记 `noexcept`，容器才会放心选择移动，避免大规模拷贝。

---

### Q12. Rule of Five 和 Rule of Zero 是什么？

- **Rule of Five**：直接管理资源的类需要一并考虑 析构、拷贝构造、拷贝赋值、移动构造、移动赋值。
- **Rule of Three** 的现代扩展：只定义其中一个，通常五个都要明确（`= default` / `= delete` / 自定义）。
- **Rule of Zero**：优先用 `std::vector`、`std::string`、智能指针等管理资源，自己不写特殊成员函数，最安全、最好维护。

```cpp
class Buffer {
    std::vector<float> data_;
public:
    explicit Buffer(std::size_t n) : data_(n) {}
};  // 五个特殊成员函数全部自动正确
```

---

## 五、智能指针

### Q13. `unique_ptr` 的语义是什么？`get`、`reset`、`release` 有什么区别？⭐

**一句话**：`unique_ptr` 表达独占所有权，不可拷贝、可以移动；对象离开作用域自动释放。

```cpp
auto p = std::make_unique<int>(10);
// auto q = p;              // 编译错误
auto q = std::move(p);      // 所有权转移，p 变为空

int* raw = q.get();         // 只观察，不转移所有权
q.reset();                  // 释放当前对象并置空
int* r = q.release();       // 放弃所有权但不释放，需要调用方 delete
```

- `get()`：拿裸指针，所有权仍在智能指针手里。
- `reset()`：释放当前对象（可传入新指针）。
- `release()`：放弃所有权、返回裸指针，**不释放**；忘记接管会泄漏。
- 数组形式：`std::make_unique<float[]>(1024)`。
- 优先 `make_unique`，少写 `new`，异常安全更好。
- 典型用法：推理引擎独占 `model_`、`scheduler_`、`memory_pool_`。

---

### Q14. `shared_ptr` 怎么实现？有什么开销？它是线程安全的吗？⭐

**一句话**：`shared_ptr` 通过控制块做引用计数，最后一个强所有者销毁时释放对象；引用计数原子操作有开销，且只保证控制块计数安全，不保证对象线程安全。

控制块通常保存：

- 强引用计数。
- 弱引用计数。
- 删除器。
- 可能还有分配器信息。

常见 64 位实现大小：`unique_ptr` 8 字节，`shared_ptr` 16 字节（两个指针：对象指针 + 控制块指针），具体由实现决定。

线程安全要分层说：

- 不同 `shared_ptr` 实例共享同一控制块时，引用计数的增减有线程安全保证。
- **被管理对象本身不会因此线程安全**。
- 对**同一个 `shared_ptr` 变量**并发读写（如一个线程 reset、另一个线程拷贝）是数据竞争，需要额外同步。

工程上：高频调度路径避免不必要的 `shared_ptr` 拷贝（原子操作 + 缓存行竞争）；能用 `unique_ptr` 或引用/裸指针观察就别用 `shared_ptr`。

---

### Q15. `shared_ptr` 循环引用会怎样？`weak_ptr` 怎么解决？⭐

```cpp
struct B;
struct A { std::shared_ptr<B> b; };
struct B { std::shared_ptr<A> a; };

auto a = std::make_shared<A>();
auto b = std::make_shared<B>();
a->b = b;
b->a = a;   // 外部变量销毁后，两者强引用计数仍为 1，泄漏
```

解决：把不需要拥有资源的一侧改为 `weak_ptr`。

```cpp
struct B { std::weak_ptr<A> a; };
```

- `weak_ptr` 不增加强引用计数，不阻止对象销毁。
- 使用时 `lock()` 获取临时 `shared_ptr`，对象已销毁则返回空：

```cpp
if (auto ptr = weak.lock()) {
    // 在 ptr 生命周期内对象保活
}
```

- 适用场景：缓存、观察者、父子/双向关系中的非拥有方向。

---

### Q16. `T*`、`T&`、`unique_ptr`、`shared_ptr`、`weak_ptr` 怎么选？

| 类型 | 所有权语义 | 常见用途 |
|---|---|---|
| `T*` | 不表达所有权 | 非拥有访问、底层内存操作 |
| `T&` | 非拥有引用 | 必须存在的对象参数 |
| `unique_ptr<T>` | 独占所有权 | 独占组件、Buffer |
| `shared_ptr<T>` | 共享所有权 | 多模块共同持有 |
| `weak_ptr<T>` | 非拥有观察 | 缓存、观察者、打破循环引用 |

选之前先问三个问题：

1. 谁拥有资源？
2. 谁负责释放？
3. 资源需要存活多久？

---

## 六、内存对齐与缓存局部性

### Q17. 什么是内存对齐？结构体为什么有 Padding？⭐

**一句话**：对象起始地址要满足对齐边界；编译器插入 Padding，保证每个成员和结构体数组元素都满足对齐要求。

常见 x86-64 典型值：

| 类型 | `sizeof` | `alignof` |
|---|---|---|
| `char` | 1 | 1 |
| `short` | 2 | 2 |
| `int` / `float` | 4 | 4 |
| `double` / `void*` | 8 | 8 |

```cpp
struct A { char a; double b; int c; };  // sizeof 通常 24
struct B { double b; int c; char a; };  // sizeof 通常 16
```

A 的布局：

| 成员 | 偏移 | 大小 |
|---|---|---|
| `a` | 0 | 1 |
| Padding | 1 | 7 |
| `b` | 8 | 8 |
| `c` | 16 | 4 |
| 尾部 Padding | 20 | 4 |
| 合计 | | 24 |

- 尾部 Padding 保证结构体数组中每个元素的对齐。
- 调整成员顺序（大到小）可减少 Padding，但要考虑 ABI 兼容、序列化格式和访问模式，不能只追求最小尺寸。
- 数百万对象时，每对象省几字节也很可观。

---

### Q18. `alignas`、`alignof`、`offsetof` 怎么用？CUDA 里有什么对齐要求？

```cpp
struct alignas(64) Data { int value; };

sizeof(Data);              // 通常 64
alignof(Data);             // 64
offsetof(A, b);            // 查看标准布局类型成员偏移
```

- `alignas` 指定对齐，`alignof` 查询对齐，`offsetof` 查成员偏移。
- CUDA 的 `float4` 通常 16 字节且要求 16 字节对齐；满足对齐等条件时，向量化访存可以减少内存指令开销。
- 对齐还与 SIMD、缓存行、false sharing 有关。

---

### Q19. 什么是 Cache Line？时间局部性和空间局部性有什么区别？为什么按行遍历二维数组更快？⭐

**一句话**：CPU 以 Cache Line（常见 64 字节）为单位搬运数据；连续访问能复用整条缓存行，跨步/按列访问会浪费带宽。

- 64 字节缓存行可容纳 16 个 `float`。
- **时间局部性**：刚访问的数据不久后还会被访问（循环中反复用同一元素）。
- **空间局部性**：访问某地址后，附近地址很快也会被访问（连续遍历数组）。
- 步长 16 个 `float`（64 字节）时，每次访问可能都落到新的缓存行，利用率低。

行优先 vs 列优先：

```cpp
for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
        sum += matrix[i][j];   // 行优先，连续，空间局部性好

for (int j = 0; j < N; ++j)
    for (int i = 0; i < N; ++i)
        sum += matrix[i][j];   // 列优先，跨步，缓存利用率低
```

C++ 原生二维数组是行优先（Row-major）布局。对足够大的矩阵，按行遍历往往明显更快。矩阵乘法的 Tiling 就是把小块数据放进 Cache / Shared Memory 反复利用。

---

### Q20. AoS 和 SoA 有什么区别？怎么选？

```cpp
// AoS: 一个 Token 的字段连续
struct Token { int id; float score; float probability; };
Token tokens[1024];

// SoA: 同一字段的数据连续
struct Tokens {
    int ids[1024];
    float scores[1024];
    float probabilities[1024];
};
```

- 只访问某个字段（如所有 `score`）：SoA 更利于连续访问和 SIMD。
- 每次都要一个对象的全部字段：AoS 也可能更合适。
- 没有绝对最优，取决于访问模式和计算方式；GPU 上还涉及合并访存。

---

### Q21. 什么是 False Sharing（伪共享）？如何避免？⭐

**一句话**：多个线程修改同一 Cache Line 内的不同变量，逻辑上无关，但缓存一致性协议会让缓存行在核心间反复转移，拖慢性能。

```cpp
struct Counters {
    std::atomic<int> a{0};
    std::atomic<int> b{0};
};   // a、b 很可能在同一缓存行
```

缓解：

```cpp
struct Counters {
    alignas(64) std::atomic<int> a{0};
    alignas(64) std::atomic<int> b{0};
};
```

- 假设目标 CPU 的 Cache Line 为 64 字节；C++17 可了解 `std::hardware_destructive_interference_size`。
- 常见于多线程调度器、线程池、并发队列、性能计数器。
- 与之相对的是 False Sharing 的反面：把常一起访问的数据放同一缓存行（`hardware_constructive_interference_size`）。

---

## 七、内存池与工程实践

### Q22. 设计一个简单内存池，接口和边界条件怎么考虑？⭐

思路：**一次性预分配一大块连续内存，切成固定大小块，用空闲链表管理**。分配/回收都是 O(1)。

```cpp
class MemoryPool {
    std::vector<float> pool_;        // 底层连续内存
    std::vector<float*> free_list_;  // 空闲块指针
    std::size_t block_size_;         // 每块元素数
    std::size_t block_count_;
public:
    MemoryPool(std::size_t block_size, std::size_t block_count);
    float* allocate();               // 取一块，空池抛 bad_alloc
    void deallocate(float* block);   // 归还
};
```

实现要点：

- 构造时 `pool_.resize(block_size * block_count)`，把每个块首地址放进 `free_list_`；`free_list_.reserve(block_count_)` 避免扩容开销。
- 溢出检查：`block_count > pool_.max_size() / block_size` 时拒绝，防止乘法溢出。
- 分配：`free_list_` 非空则 `back()` + `pop_back()`；空则抛 `std::bad_alloc`。
- 回收：`nullptr` 直接忽略；把指针 push 回 `free_list_`。
- 示例中禁用拷贝和移动：池独占底层存储，拷贝会重复拥有/别名同一块内存；移动本可实现，但为简化语义先禁用。

边界与生产化：

- **重复归还 / 非本池指针**：示例依赖调用者保证；生产版应做范围检查 + 位图/使用标记，检测 double free 和非法指针。
- **线程安全**：加锁、每线程一个池、或 lock-free 空闲栈；锁本身可能成为瓶颈。
- **对齐**：块首地址要满足使用方的对齐要求（如 16/64 字节）。
- **多尺寸**：固定块大小会产生内部碎片，实际分配器通常按 size class 分多个池。
- **生命周期**：池销毁前必须确保所有块已归还，或由池统一释放。

---

### Q23. 内存池为什么快？什么情况下反而不划算？⭐

快的原因：

- 稳态下没有 `malloc/free` 的元数据查找、空闲链表维护、锁竞争和 `brk/mmap` 系统调用。
- 分配/回收是 O(1) 的指针操作，延迟可预测。
- 块来自同一大块连续内存，缓存局部性更好。
- 避免频繁分配释放造成的碎片。

不划算 / 要注意：

- **初始化成本**：预分配大块内存本身有开销；只分配一次就用完的场景，池的初始化可能比直接 `new` 更贵。
- **内存占用**：预分配即占用，块大小和数量估计不准会浪费。
- **固定块大小**：大块小用产生内部碎片，需要多级 size class。
- **并发**：全局池的锁可能抵消收益；需要 per-thread / per-CPU 设计。
- **对比对象**：glibc 的 tcache 等机制已经缓存了小对象，`new/delete` 稳态未必慢；benchmark 必须模拟真实分配模式。

---

### Q24. 如何公平地 benchmark `new/delete` 和内存池？⭐

要点：

1. **两边做完全相同的实际工作**：分配、写数据、读数据、释放，不能只测分配不触碰内存。
2. **warmup**：先跑一段，排除首次分配、页错误、缓存冷启动。
3. **防止优化**：用 `__attribute__((noinline))` 阻止内联，用 `volatile` sink 消费写入结果，避免整个循环被优化掉。
4. **足够多的迭代**，取平均/中位数；必要时绑定 CPU、固定频率，减少噪音。
5. **单独测池初始化**，报告中同时给出「池 + 初始化」和「池摊销后」两个数字。
6. 明确数据规模、块大小、块数量、迭代次数。

本机实验参数（`ex3_compare.cpp`）：

- 迭代 1000 万次，块大小 1024 个 `float`（4 KB），池 128 块（512 KB），warmup 10 万次。
- 池只创建一次、循环内反复 allocate/deallocate，因此测的是**稳态摊销**；如果业务只分配一次，初始化成本占主导，结论会不同。
- 两边都在 `process()` 里写 `data[0]`、`data[1]` 并写入 volatile sink，保证工作量和访存一致。

**追问：为什么不能用简单的 `time` 命令测？**
进程启动、动态链接、首次缺页等开销会混入；要测的是目标操作本身，需在进程内分段计时并 warmup。

---

### Q25. PyTorch 的 Caching Allocator 和 vLLM 的 KV Cache Block 管理与内存池是什么关系？

**一句话**：思想同源——**预分配 + 复用 + 减少昂贵的底层分配**；但粒度、数据结构和策略不同。

PyTorch CUDA Caching Allocator：

- `cudaMalloc/cudaFree` 开销大，且可能同步设备，不能在热路径频繁调用。
- 释放的显存块不立刻还给驱动，而是按大小/Stream 缓存起来，下次复用。
- 目的：降低分配开销、减少碎片、支持多 Stream 的复用规则。

vLLM 的 KV Cache Block 管理（接口层面）：

- 启动时按显存预算预分配 KV Cache，切成固定大小的 block（例如每块容纳固定 token 数）。
- 用 block table 维护「逻辑块 → 物理块」映射，支持 PagedAttention 的非连续存储。
- 空闲块队列负责分配/回收；前缀共享等场景用引用计数管理同一物理块。
- 与通用内存池的差异：块大小与 token 数绑定，管理的是推理请求的逻辑视图，而不只是字节级分配。

答题时先说共同点（预分配、复用、避免频繁 cudaMalloc），再说差异（固定 size class vs token 块、free list vs block table、引用计数/前缀缓存）。

---

## 八、与 AI Infra 的联系

### Q26. PyTorch 的 `transpose` 为什么不复制数据？`stride`、`contiguous` 是什么？⭐

**一句话**：Tensor 由 Storage + Shape/Stride 元数据组成；`transpose` 只改元数据，`contiguous()` 在需要连续布局时才真正复制。

```python
import torch

a = torch.arange(12).reshape(3, 4)
b = a.T
c = b.contiguous()
```

| Tensor | Shape | Stride | 是否连续 |
|---|---|---|---|
| `a` | (3, 4) | (4, 1) | 是 |
| `b` | (4, 3) | (1, 4) | 否 |
| `c` | (4, 3) | (3, 1) | 是 |

- 普通二维 Strided Tensor 的元素地址：

```text
addr(i, j) = data_ptr + (i * s0 + j * s1) * element_size
```

- `a` 与 `b` 通常共享底层 Storage，转置只交换 shape/stride。
- `b.contiguous()` 重新生成连续布局并复制数据。
- 非连续 Tensor 传给某些 kernel 前可能需要 `contiguous()`，否则性能下降或直接报错。
- 这与 C++ 的指针 + 行优先布局是同一件事的不同抽象。

---

### Q27. CPU 和 GPU 的存储层次有什么不同？后续优化要关注什么？

CPU：

- Registers → L1 → L2 → L3 → DRAM。

GPU：

- Registers（线程私有）→ Shared Memory（线程块内共享，软件显式管理）→ L1 Cache（SM 局部）→ L2 Cache（设备级）→ Global Memory（显存）。

关键区别：GPU 的 Shared Memory 是**软件显式管理**的存储空间，不等同于 CPU L1 Cache，也不是严格串联的缓存层级。

后续 CUDA 优化重点：

- Coalesced Access：合并访存。
- Shared Memory Tiling：共享内存分块。
- Bank Conflict：存储体冲突。
- Occupancy：占用率。
- Register Pressure：寄存器压力。
- Memory Bandwidth：内存带宽。

---

<a id="day3"></a>

# Day 3：C++ 多线程与并发

> **复习重点**　用“谁持有数据、谁修改状态、谁负责退出”讲清[线程安全队列](<../Day3_C++ 多线程和并发/ex1_thread_safe_queue.cpp>)和[线程池](<../Day3_C++ 多线程和并发/ex2_thread_pool.cpp>)。

## 一、线程与生命周期

### Q1. 进程与线程分别适合承担什么工作？

进程有独立的虚拟地址空间，适合隔离服务和故障。线程共享进程内的堆和文件描述符，各自保存栈和寄存器状态，适合共享任务队列。

**追问**　推理服务为什么拆进程？API Server 处理连接和请求，Engine Core 负责调度并驱动执行。分开后要考虑 IPC、排队和取消请求的成本。

### Q2. 并发和并行怎么区分？

单核轮流推进多个请求也能并发。多个核同时处理不同请求才体现 CPU 并行。判断是否提速要看可并行部分、资源竞争和调度成本。

### Q3. `join()` 和 `detach()` 有什么区别？⭐

`join()` 等待线程结束，线程完成与成功返回的 join 同步。`detach()` 解除关联，后台线程可能比创建者活得更久。销毁仍然 joinable 的 `std::thread` 会触发 `std::terminate`。

**追问**　后台任务按引用捕获局部变量安全吗？函数返回后引用可能悬空。可以按值捕获，或确保作用域结束前完成 join。

## 二、同步与共享状态

### Q4. 为什么多个线程执行 `counter++` 会出错？⭐

普通自增涉及读、改、写。两个线程可能同时读到 7，各自写回 8。在 C++ 中，无同步的冲突访问构成数据竞争，行为未定义。

**追问**　只统计次数可以用 `counter.fetch_add(1, std::memory_order_relaxed)`。即使 counter 是原子变量，拆成独立的 load 和 store 仍可能丢更新。

### Q5. `lock_guard` 和 `unique_lock` 怎么选？

两者都能在离开作用域时自动释放持有的锁。固定临界区用前者。需要延迟加锁、临时解锁或转移锁所有权时用后者。

### Q6. 条件变量等待为什么用 `unique_lock`？⭐

`std::condition_variable::wait` 需要原子地释放互斥锁并进入等待，醒来后重新加锁才能返回。一直抱着锁睡眠会让生产者无法修改队列。

### Q7. 被唤醒后为什么还要检查谓词？⭐

可能发生虚假唤醒，也可能另一个消费者先拿走任务。通知不会替你保存任务，真正要检查的是锁保护下的队列和关闭状态。

**追问**　关闭时用 `notify_all()`，让所有等待者都能检查退出条件。正常插入一个任务通常只需 `notify_one()`。

以出队为例，关闭后先取完剩余任务。

```cpp
std::unique_lock<std::mutex> lock(m);
cv.wait(lock, [&] { return closed || !q.empty(); });
if (q.empty()) return false;  // 谓词成立且队列为空，说明已经关闭
out = std::move(q.front());
q.pop();
return true;
```

### Q8. 什么时候用 atomic，什么时候用 mutex？⭐

独立计数或简单状态转换可以用原子操作。要同时维护队列、容量与关闭标志的一致性，用同一把互斥锁更容易验证。原子操作也可能产生缓存行争用。

**追问**　怎样发布一份写好的数据？单次发布时，生产者写完数据再 release 存储标志，消费者用 acquire 读到该次发布后再读数据。发布后还要避免并发改写。

### Q9. CAS 失败时发生了什么？

`compare_exchange_weak(expected, desired)` 比较当前值与预期值，相等时尝试更新。失败时会用观察值刷新 expected，也允许虚假失败。循环重试时要据此重算 desired。

**追问**　若值经历 A→B→A，比较可能成功却漏掉中间变化。依赖变更历史时可引入版本号。

## 三、死锁与线程池

### Q10. 死锁的四个必要条件是什么？怎么破坏？⭐

互斥、持有并等待、不可抢占、循环等待。两个线程按相反顺序获取 A、B 就可能形成环。统一锁顺序，或用 `std::scoped_lock lock(a, b);` 协调多锁获取。

**追问**　为什么不能持队列锁 join？工作线程也需要这把锁才能发现停止标志并退出。

### Q11. 每个线程写自己的计数器，为什么还会慢？

相邻计数器可能落在同一缓存行。多核写入会反复争夺该行的写权限，形成伪共享。可在线程内局部累加再汇总，或按缓存行隔开热点字段。

### Q12. 如何实现能安全退出的线程池？⭐

构造时启动固定数量的工作线程。提交时在锁内检查 stop 并入队，随后唤醒消费者。工作线程在锁内取任务，释放锁后执行。关闭时在锁内设置 stop，解锁后唤醒全部线程并逐一 join。

**追问**　如何保证已接收任务不丢？仅在 `stop && tasks.empty()` 时退出。若只检查 stop，队列中尚未开始的任务会被丢弃。

### Q13. 如何解释 1、2、4、8 个线程的加速曲线？

固定任务总量和计算内容，验证结果一致后比较中位耗时。加速比为 T₁/Tₚ，效率为加速比除以 p。若 8 线程反而变慢，先增大单任务粒度，再检查锁等待、核数限制与内存带宽。

<a id="day4"></a>

# Day 4：Linux 进程与性能分析

> **复习重点**　按[当天笔记](<../Day4_Linux 进程、性能分析/Day04_Linux_OS_and_Performance.md>)区分 CPU 正在计算、线程在等待、内存访问慢这三种情况。

## 一、调度与虚拟内存

### Q1. Linux 下如何区分进程和线程？

同一进程内的线程共享地址空间，各自有独立的线程 ID 和调度状态。用 `top -H -p PID` 展开线程，能发现总利用率背后是否只有一个工作线程忙。

### Q2. 为什么同进程线程切换通常更便宜？

两者都要保存和恢复执行上下文。同进程线程通常沿用同一地址空间，减少切换页表及重建地址转换缓存的成本。跨核迁移仍可能破坏局部性。

### Q3. 上下文切换一定清空 Cache 吗？

通常不会。新任务访问不同的工作集，会逐渐替换旧缓存行。原任务恢复时可能遭遇更多失效。要结合迁核次数和缓存事件验证。

### Q4. 为什么要有虚拟内存？

页表把虚拟页映射到物理页，同时记录权限。不同进程可以使用相同虚拟地址访问不同数据，也可以显式映射同一物理页实现共享。

### Q5. `malloc(1 GiB)` 成功后 RSS 会立刻增加 1 GiB 吗？⭐

Linux 常按需分配物理页。申请可能只扩大虚拟地址空间，逐页写入才明显增加驻留内存。分配器复用旧页也会影响结果。

**追问**　如何验证？分别在申请前、申请后、逐页写入后读取 `/proc/PID/status` 的 VmSize 和 VmRSS，并观察缺页计数。

### Q6. Minor 和 Major Page Fault 有什么区别？⭐

Minor 无需从后备存储读入页面，例如匿名页首次写入、写时复制。Major 需要存储 I/O，例如映射文件的目标页尚未进入页缓存。

**追问**　冷启动时缺页很多就说明磁盘慢吗？先分开统计两类缺页，再与 I/O 和请求延迟对齐。

### Q7. TLB Miss 一定触发 Page Fault 吗？

TLB 缓存地址转换。未命中时，若页表已有合法映射，遍历页表即可继续。页面不存在或权限不符才可能触发缺页异常，由内核处理，非法访问还可能收到 SIGSEGV。

## 二、缓存与系统调用

### Q8. 为什么顺序扫描 vector 通常快于 list？

连续元素能共享一次缓存行加载，预取器也容易预测下一个地址。链表需要先读出 next 指针，下一次访问依赖本次结果，很难并行隐藏延迟。

### Q9. 怎样验证伪共享？

保持线程数和写入次数相同，对照紧密排列与分隔缓存行的独立原子计数器。固定线程位置并重复测量，若填充后明显变快，可再用支持的平台上的 `perf c2c` 检查争用行。

### Q10. 系统调用一定导致线程切换吗？⭐

系统调用使当前线程进入内核态。若能立即完成，仍由该线程返回用户态。阻塞读等待数据时，调度器才可能换另一个线程执行。

### Q11. 为什么无竞争的 mutex 可能没有系统调用？

常见实现先在用户态用原子指令尝试获取锁。竞争严重、需要休眠或唤醒时才进入 futex 等内核路径。因此没有 futex 记录也可能存在自旋开销。

## 三、现场排查

### Q12. 多线程程序卡住，怎么定位死锁？⭐

先看各线程 CPU 状态，再在可暂停的复现场景用 GDB 抓所有线程栈。列出每个线程持有和等待的资源，寻找依赖环。多个线程停在条件变量上也可能只是队列暂时为空。

```bash
gdb -p "$PID"
# 在 GDB 中执行
info threads
thread apply all bt
detach
quit
```

### Q13. 如何定位 CPU 性能瓶颈？⭐

先确定慢的是吞吐还是尾延迟。用 top 看热线程，用 perf stat 看指令、周期与切换，再用 perf record 找到消耗 CPU 的调用栈。如果墙钟时间很长而 CPU 采样很少，转查阻塞与 I/O。

```bash
# PID 设为目标进程号，分别采集相同负载下的 10 秒窗口
perf stat -e cycles,instructions,context-switches,page-faults -p "$PID" -- sleep 10
perf record -g -p "$PID" -- sleep 10
perf report
# 单独观察系统调用，采样结束按 Ctrl+C
strace -f -c -p "$PID"
```

**追问**　strace 会扰动被跟踪程序，尤其是系统调用密集的负载。用它定位调用模式，基准耗时另测。

### Q14. PagedAttention 和操作系统分页有什么联系？

两者都把逻辑连续的数据映射到可分散存放的物理块。OS 借页表完成虚拟地址转换，PagedAttention 通过块表定位 KV Cache，由注意力内核按表访问。块表本身不会自动触发操作系统换页。

### Q15. GPU 利用率低，先查哪里？⭐

先看请求队列和实际 batch，再看 GPU 时间线。有长空隙就对齐 CPU 分词、调度、同步与传输。若 kernel 连续但吞吐低，再检查并行度和访存。

**追问**　如何验证供给不足？固定输入、预先放到 GPU 上，逐步加回数据准备和请求处理，比较每一步带来的空隙。

<a id="day5"></a>

# Day 5：C++ 工程化与 Python 接口

> **复习重点**　沿着[内存池工程](<../Day5_C++ 工程化和 Python-C++ 接口/ex2/>)讲清编译、链接、导入、调用和测试。

## 一、构建与链接

### Q1. C++ 源文件如何变成可执行文件？⭐

预处理展开头文件和宏，编译生成汇编，汇编产生目标文件，链接解析跨文件符号并生成最终产物。缺少声明通常在编译时报错，声明存在但实现未链接通常报 `undefined reference`。

### Q2. 静态库和动态库怎么选？

静态库通常是目标文件归档，链接器把所需目标代码合入产物。动态库在加载或运行时解析，便于共享和单独更新，但要保证部署环境能找到兼容版本。

### Q3. CMake、Make 和 G++ 各做什么？

CMake 根据目标和依赖生成构建规则，Make 或 Ninja 按规则执行增量构建，G++ 驱动编译和链接。以下命令在含 CMakeLists.txt 的项目目录执行。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel --verbose
```

**追问**　头文件路径何时用 PUBLIC？如果调用方也要包含该目录中的公开头文件，使用 PUBLIC 传递给依赖者。仅实现内部使用则选 PRIVATE。

### Q4. 为什么静态库链接进 Python 扩展也可能需要 `-fPIC`？⭐

最终扩展是可加载到不同虚拟地址的共享对象。参与链接的目标文件也需要适合这种加载方式。可在静态库目标上设置 `POSITION_INDEPENDENT_CODE ON`，再重编该库。

## 二、跨语言调用

### Q5. Python 如何调用这里的 C++ 内存池？⭐

可用 ctypes 调 C 接口，也可用 pybind11 构建扩展。[绑定代码](<../Day5_C++ 工程化和 Python-C++ 接口/ex2/bindings/bindings.cpp>)用 `PYBIND11_MODULE` 注册模块，`py::class_` 注册类，再用 `.def` 暴露方法。

```python
import memory_pool_cpp as mp
pool = mp.MemoryPool(block_size=64, block_count=8)
assert pool.capacity() == pool.available() == 8
assert pool.used() == 0
```

当前绑定提供构造、状态查询与打印。分配和回收尚未暴露，不能用这段 Python 代码验证块复用。

### Q6. pybind11 默认会释放 GIL 吗？⭐

在常规启用 GIL 的 CPython 中，从 Python 进入绑定函数通常仍持有 GIL。长时间纯 C++ 计算可以用 `py::gil_scoped_release` 限定释放范围，操作 Python 对象前重新获取。

**追问**　释放后同一个池能被多个线程安全修改吗？仍需 C++ 侧同步保护空闲链表和计数。

### Q7. 把 Python list 传给 `const std::vector<float>&` 会拷贝吗？

使用 pybind11 的 STL 自动转换时，通常要逐元素转换并创建临时 vector。const 引用省去 C++ 内部的一次传值拷贝，跨语言转换仍然存在。

### Q8. 如何做到零拷贝？⭐

通过 NumPy buffer 或 Tensor 数据指针访问已有存储。核对 dtype、device、shape、stride 和可写性，确保底层所有者存活到最后一次访问结束。

**追问**　返回池内存的视图有什么风险？即使池对象还活着，该块也可能被回收复用。需要绑定块的所有权，等视图及异步工作结束再归还。

### Q9. API 与 ABI 有什么区别？

API 约定源码怎样调用。ABI 约定编译后如何传参、布局对象和查找符号。头文件相同也可能因编译器或标准库 ABI 选项不同而无法加载。

## 三、验证与排障

### Q10. 如何测试内存池和 CUDA 算子？⭐

内存池检查初始状态、分配到空、归还复用和异常输入。每步验证 `available + used == capacity`。C++ 侧覆盖资源操作，Python 侧覆盖模块导入与已绑定接口。

**追问**　CUDA 算子对照 PyTorch，覆盖非整块尺寸、不同精度和支持的布局。检查 shape、dtype 和误差，显式同步以暴露异步错误。

### Q11. 为什么换成 C++ 可能更慢？

一次调用的总成本包括 Python 调度、参数转换、分配、计算和结果返回。若每次只处理一个数字，固定开销可能占主导。把多次小调用合成一次批处理，分别测纯计算和端到端耗时。

### Q12. 导入扩展报 `undefined symbol` 怎么排查？⭐

先确认实际加载的扩展路径，再查依赖是否指向预期版本。把扩展需要的符号和依赖库导出的符号对照，最后检查 Python、PyTorch 和 C++ ABI，修正链接配置后重新构建。

```bash
# EXT 为本地扩展路径，LIB 为预期提供符号的库路径
ldd "$EXT"
readelf -d "$EXT" | grep -E 'NEEDED|RPATH|RUNPATH'
nm -D -C --undefined-only "$EXT"
nm -D -C --defined-only "$LIB"
```

**追问**　如何从 vLLM 的 Python 调用追到内核？从调用点找 `torch.ops` 的命名空间和算子名，再查算子注册、设备分发与对应 C++/CUDA 实现。具体路径随版本变化。

---

# 附录：关键数字速查

| 项目 | 数值 / 结论 |
|---|---|
| 本机 GPU | A100-SXM4-80GB，CC 8.0，108 SM |
| 本机驱动 / PyTorch | 580.196.07 / 2.8.0+cu128（CUDA 12.8） |
| A100 理论峰值 | FP32 19.5 TFLOPS；FP16 Tensor Core 312 TFLOPS |
| 本机实测 | FP32 约 7.8 TFLOPS；FP16 1024 方阵约 15、8192 方阵约 98 TFLOPS |
| matmul 计算量 | `2·n³` FLOP |
| `unique_ptr` / `shared_ptr` 常见大小 | 8 / 16 字节（64 位实现） |
| `struct A {char; double; int;}` | 通常 24 字节（含 7+4 字节 Padding） |
| `struct B {double; int; char;}` | 通常 16 字节（尾部 3 字节 Padding） |
| Cache Line | 常见 64 字节 = 16 个 float |
| 默认线程栈 | 常见 8 MB（`ulimit -s` 8192 KB） |
| 内存错误五件套 | 悬空指针、UAF、Double Free、泄漏、越界 |
