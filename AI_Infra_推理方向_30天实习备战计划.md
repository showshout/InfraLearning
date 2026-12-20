# AI Infra 推理方向：30 天大厂实习备战计划

> 面向研二学生，目标岗位：LLM Inference Infra / 大模型推理引擎研发实习生。  
> 学习周期：30 天；每日有效学习时间：4～6 小时。  
> 本文按照此前为你的个人情况制定的计划整理，适合随学随记录、逐日打卡。

## 1. 个人背景和学习目标

| 项目 | 当前情况 |
| --- | --- |
| C++ | 掌握基础语法，能写算法题 |
| Python / PyTorch | 熟练，使用过 PyTorch |
| GPU | 实验室有 NVIDIA GPU，可以使用 |
| 研究方向 | 深度学习 / 大模型算法 |
| 岗位方向 | 推理 Infra |
| 时间 | 每天 4～6 小时 |

你的优势是模型计算和深度学习基础，主要需要补齐 C++ 工程能力、Linux 系统、GPU 底层、推理引擎架构以及性能分析。不要重新从头学习 Python、PyTorch，也不要同时把训练系统、复杂算子、分布式集群都当成主线。

**主线：C++ → Linux → CUDA → vLLM → KV Cache → Scheduler → Profiling → Benchmark。**

最终作品集项目：**LLM Inference Performance Lab（大模型推理服务与性能优化实验平台）**。

一个月结束时，目标是能够独立部署、压测和分析一个真实的 LLM 推理服务，解释其核心实现，并用可复现实验验证自己的分析，而不只是调用 API。

## 2. 时间规划

| 阶段 | 天数 | 重点 |
| --- | --- | --- |
| 第一阶段 | Day 1～5 | C++、Linux、系统基础 |
| 第二阶段 | Day 6～10 | GPU、CUDA、Triton、推理基础 |
| 第三阶段 | Day 11～19 | vLLM、KV Cache、调度、性能测试 |
| 第四阶段 | Day 20～25 | 算子优化、Profiling、分布式推理 |
| 第五阶段 | Day 26～30 | 项目整合、技术报告、面试与投递 |

### 每天 5 小时参考安排

- 09:00～10:00（1h）：学习原理、官方文档。
- 10:00～11:00（1h）：论文或源码阅读。
- 14:00～16:30（2.5h）：动手编码、运行实验、排查问题。
- 16:30～17:00（0.5h）：复盘、整理笔记、面试题、Git 提交。

时间不足时优先完成核心实验与正确性测试，延后可选扩展任务。面试准备可每天持续安排 20～30 分钟，并从 Day 15 左右开始投递。

## 3. 核心学习资料

| 资料 | 使用方式 |
| --- | --- |
| [vLLM 官方文档](https://docs.vllm.ai/) | 架构、Serving、Engine Arguments、Benchmark、性能与并行配置 |
| [vLLM GitHub 源码](https://github.com/vllm-project/vllm) | 阅读与本地安装版本对应的 tag，重点关注 V1 架构 |
| [PagedAttention 原论文（SOSP 2023）](https://arxiv.org/abs/2309.06180) | Introduction、Background、Design、Evaluation |
| [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) | SIMT、线程层次、内存层次、CUDA 编程 |
| [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | 合并访存、带宽、性能优化 |
| [Triton 官方教程](https://triton-lang.org/main/getting-started/tutorials/index.html) | Vector Addition、Fused Softmax、Matrix Multiplication |
| [Nsight Systems 文档](https://docs.nvidia.com/nsight-systems/) | CPU/GPU 时间线、CUDA API、Kernel 与数据传输 |
| [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | 算子耗时、调用栈、显存分析 |
| [PyTorch Distributed](https://docs.pytorch.org/docs/stable/distributed.html) | Collective、Gloo、NCCL、分布式基础 |
| [NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/) | GPU 集合通信与拓扑 |
| [Transformers 文档](https://huggingface.co/docs/transformers/) | 模型加载、Generation、KV Cache |
| [pybind11 文档](https://pybind11.readthedocs.io/) | C++ 与 Python 绑定 |
| [FlashAttention 论文（选读）](https://arxiv.org/abs/2205.14135) | IO-aware Attention 与 GPU 访存优化 |

源码路径、配置项和 CLI 参数可能随版本变化。建立固定版本实验环境，在仓库中记录具体 commit/tag；以下路径用于导航，以实际版本为准。

---

# 第一阶段：Day 1～5｜系统基础与 C++ 工程能力

目标：从会写算法题，提升到能够阅读系统代码并编写、调试基础 C++ 工程。

## Day 1：GPU 环境盘点与开发环境搭建

- [ ] **学习内容**
  - Linux 文件、进程、权限、SSH、tmux、Git 常用操作。
  - NVIDIA Driver、CUDA Toolkit、CUDA Runtime、PyTorch CUDA 版本的关系。
  - GPU 型号、显存、Compute Capability。
- [ ] **代码实验**
  1. 使用 `nvidia-smi` 查看 GPU 型号、显存、驱动、利用率。
  2. 检查 `nvcc`、Python、PyTorch 与 CUDA 环境。
  3. 编写 PyTorch GPU 矩阵乘法程序，确认 GPU 计算正常。
  4. 记录 GPU 空闲显存、计算耗时、软件版本。
- [ ] **阅读：** CUDA Programming Guide 的基本概念章节。
- [ ] **产出：** `environment.md`、GPU 环境测试脚本。

## Day 2：C++ 内存管理

- [ ] **学习内容**
  - 指针、引用、对象生命周期、栈与堆。
  - RAII、移动语义、unique_ptr、shared_ptr。
  - 内存对齐、缓存局部性。
- [ ] **代码实验**
  1. 实现一个 RAII Buffer 资源管理类。
  2. 实现固定大小对象的简单内存池。
  3. Benchmark：比较频繁 new/delete 与内存池分配的耗时，并分析差异（内存池并不保证更快）。
- [ ] **源码阅读：** 浏览 vLLM KV Cache Block 管理模块，初步了解分配、释放接口。
- [ ] **产出：** C++ 内存池、正确性测试和 Benchmark。

## Day 3：C++ 多线程与并发

- [ ] **学习内容**
  - std::thread、mutex、condition_variable、atomic。
  - 生产者消费者模型、线程安全。
  - 竞态条件、死锁、伪共享。
- [ ] **代码实验**
  1. 实现线程安全队列。
  2. 实现支持任务提交与正常关闭的简单线程池。
  3. 测试 1/2/4/8 个线程处理同一类任务的耗时。
- [ ] **源码阅读：** 观察 vLLM V1 的 API Server 和 Engine Core 如何划分进程职责。
- [ ] **产出：** 多生产者、多消费者队列及线程池 Demo。

## Day 4：Linux 进程与性能分析

- [ ] **学习内容**
  - 进程、线程、上下文切换。
  - 虚拟内存、Page Fault、CPU Cache。
  - 系统调用、top、perf、strace、gdb。
- [ ] **代码实验**
  1. 写一个 CPU 密集型程序。
  2. 写一个频繁分配内存的程序。
  3. 使用 perf 分析 CPU 热点和缓存相关指标（取决于服务器权限）。
  4. 使用 GDB 调试多线程程序，用 strace 观察系统调用。
- [ ] **阅读：** Linux 进程内存及性能分析工具相关手册。
- [ ] **产出：** Linux 性能分析实验记录。

## Day 5：C++ 工程化与 Python/C++ 接口

- [ ] **学习内容**
  - CMake，编译、链接、静态库、动态库。
  - Python 与 C++ 的交互方式、pybind11。
  - 单元测试、工程目录组织。
- [ ] **代码实验**
  1. 将 Day 2 的内存池封装为 C++ 库。
  2. 使用 pybind11 暴露 Python 接口，明确内存所有权。
  3. Python 调用 C++ 模块并进行测试。
- [ ] **源码阅读：** vLLM Python 前端与底层执行模块之间的调用边界，例如 Python 自定义算子入口和 csrc 目录。
- [ ] **产出：** 一个可构建、可测试、可从 Python 调用的 C++ 模块。

### 阶段验收

能够解释 RAII、对象生命周期、多线程同步和虚拟内存；能够实现简单内存池、队列及线程池，并使用 GDB、perf 等工具排查基础问题。不要求达到完整 C++ 后端校招的深度。

---

# 第二阶段：Day 6～10｜GPU、CUDA 与推理基础

目标：理解 GPU 的真实执行和访存过程，建立可靠的算子计时及模型推理性能分析能力。

## Day 6：GPU 架构

- [ ] **学习内容**
  - CPU 与 GPU 执行模型。
  - SM、Warp、Thread Block、逻辑线程与物理硬件的关系。
  - Register、Shared Memory、Global Memory。
  - Occupancy、Memory Bandwidth。
- [ ] **代码实验**
  1. 查询 GPU 属性。
  2. 测试不同规模矩阵乘法。
  3. 观察 GPU 利用率和显存占用。
- [ ] **阅读：** CUDA Programming Guide 的 SIMT 和内存层次章节。
- [ ] **产出：** GPU 执行模型与内存层次结构图。

## Day 7：CUDA Kernel 编程

- [ ] **学习内容**
  - Kernel Launch、Grid / Block / Thread 索引。
  - Host / Device 内存、数据传输。
  - 同步与异步执行、CUDA Event 计时。
- [ ] **代码实验**
  1. CUDA C++ 实现 Vector Add。
  2. CUDA 实现简单 Reduce Sum。
  3. 与 PyTorch 结果校验。
  4. 改变 Block Size，使用 CUDA Event 测试性能。
- [ ] **阅读：** CUDA Programming Guide 的线程层次、Kernel 和同步章节。
- [ ] **产出：** 两个通过正确性测试的 CUDA Kernel。

## Day 8：Triton 入门

- [ ] **学习内容**
  - Triton Program、Block、tl.load、tl.store。
  - Mask、tl.arange、Reduction。
  - Triton 与 PyTorch Tensor 的接口。
- [ ] **代码实验**
  1. Triton Vector Add。
  2. Triton Softmax。
  3. 比较 PyTorch 与 Triton 的数值误差，测试非整块尺寸。
- [ ] **阅读：** Triton 官方 Vector Addition 和 Fused Softmax 教程。
- [ ] **产出：** Triton Kernel + 正确性测试。

## Day 9：GPU 性能分析

- [ ] **学习内容**
  - Kernel Launch Overhead。
  - Memory Coalescing（合并访存）。
  - Compute Bound、Memory Bound。
  - CUDA Stream。
  - Nsight Systems 时间线。
- [ ] **代码实验**
  1. Benchmark Day 8 的 Softmax。
  2. 测试不同 Tensor Shape。
  3. 使用 Nsight Systems 观察 Kernel、CUDA API、数据传输。
  4. 分析 GPU 空闲间隙，以及 CPU 是否存在供给瓶颈。
- [ ] **阅读：** Nsight Systems User Guide、CUDA Best Practices。
- [ ] **产出：** GPU Kernel 性能分析报告。

## Day 10：Transformer 推理与 KV Cache

- [ ] **学习内容**
  - Prefill / Decode、Attention、QKV、MHA、GQA。
  - 自回归生成、KV Cache 的生成、读取、存储。
  - 模型权重与 KV Cache 显存计算、TTFT、TPOT。
- [ ] **代码实验**
  1. 用 PyTorch 实现简化 Attention。
  2. 实现不使用 KV Cache 的自回归生成 Demo。
  3. 加入 KV Cache，验证输出一致性（允许合理的浮点误差）。
  4. 比较两种实现的时间和缓存占用。
- [ ] **论文阅读：** PagedAttention 的 Introduction、Background、Design。
- [ ] **产出：** KV Cache Demo、显存计算表和性能记录。

### 阶段验收

能够解释 GPU 的逻辑与物理执行层级、合并访存、计算或访存瓶颈；能编写简单 CUDA/Triton Kernel，并正确处理异步 GPU 计时。理解模型 Prefill 和 Decode 为什么具有不同的性能特征。

---

# 第三阶段：Day 11～19｜深入 vLLM 推理框架（重点）

目标：理解推理框架的请求生命周期、缓存管理与调度机制，通过真实 GPU 测试建立性能基线。

## Day 11：部署 Hugging Face 模型，建立基准

- [ ] **学习内容**
  - Transformers 模型加载与推理流程。
  - model.generate() 的执行过程。
  - FP16、BF16。
  - 模型权重显存、KV Cache 显存、运行时开销。
- [ ] **代码实验**
  1. 根据 GPU 显存选择一个 vLLM 支持的 Instruct 模型（优先 7B/8B；资源不足时用 1B～3B）。
  2. 使用 Hugging Face Transformers 运行推理。
  3. 记录加载时间、首 Token 延迟、生成速度、峰值显存。
  4. 测试不同 Prompt 长度。
- [ ] **阅读：** Transformers Generation 文档、vLLM Architecture Overview 的入口部分。
- [ ] **产出：** Transformers 单卡推理 Benchmark，保留原始数据和模型版本。

## Day 12：部署 vLLM

- [ ] **学习内容**
  - vLLM 的定位、Offline Inference / Online Serving。
  - OpenAI Compatible API、Streaming、Sampling Parameters。
- [ ] **代码实验**
  1. 安装并固定兼容实验室 GPU 的 vLLM 版本。
  2. 加载 Day 11 的同一个模型。
  3. 使用 `vllm serve` 启动服务。
  4. 用 curl 和 Python requests 调用接口。
  5. 实现流式输出，记录端到端延迟。
- [ ] **源码阅读：** `vllm/entrypoints/cli/`、`vllm/entrypoints/openai/`。
- [ ] **产出：** 可正常访问的 OpenAI 兼容推理服务及启动脚本。

## Day 13：vLLM 整体架构与源码调用链

- [ ] **学习内容**
  - API Server、Engine Core、Scheduler、KV Cache Manager、GPU Worker、Model Runner。
  - 请求入队、调度、执行、采样、结果返回的流程。
- [ ] **代码实验**
  1. 启动 vLLM 服务并发送单个请求。
  2. 从请求入口追踪请求对象如何进入 Engine Core。
  3. 找到 Scheduler 调度及 KV Cache 分配位置。
  4. 找到 GPU Worker/Model Runner 执行模型的位置。
  5. 跟踪输出如何返回客户端。
- [ ] **重点源码**
  - `vllm/entrypoints/`
  - `vllm/v1/engine/core.py`
  - `vllm/v1/core/sched/scheduler.py`
  - `vllm/v1/worker/gpu_worker.py`
  - `vllm/v1/worker/gpu_model_runner.py`（具体以本地版本为准）
- [ ] **产出：** 一张请求执行调用链图、模块职责说明。

简化架构：

```mermaid
flowchart TD
    A[Client / Benchmark Client] --> B[API Server]
    B --> C[Engine Core]
    C --> D[Scheduler]
    D <--> E[KV Cache Manager]
    D --> F[Executor / GPU Worker]
    F --> G[Model Runner / GPU Kernels]
    G --> H[输出与流式响应]
```

## Day 14：PagedAttention 与 KV Cache 管理

- [ ] **学习内容**
  - KV Cache 数据结构、Block Size。
  - Logical Block / Physical Block、Block Table、Free Block。
  - 引用计数、Prefix Sharing、缓存释放与回收。
- [ ] **论文阅读：** 精读 PagedAttention 论文的设计与实验部分；理解论文原始设计和当前 vLLM V1 实现的区别。
- [ ] **代码实验：** 实现教学用的 KV Cache Block Manager 模拟器。
  1. Block 分配和释放。
  2. 多请求申请、资源不足处理。
  3. Prefix Sharing 和引用计数。
  4. 验证释放后再次分配，以及异常输入下的行为。
- [ ] **源码阅读：** KV Cache Manager、Block Pool 等模块及其测试（在对应 tag 下查找）。
- [ ] **产出：** `block_manager.py` 和单元测试。

接口参考：

```python
class KVCacheManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))
        self.request_blocks = {}

    def allocate(self, request_id, num_tokens):
        # 计算所需 Block 数量，从空闲池中分配
        pass

    def release(self, request_id):
        # 释放请求持有的 Block，考虑引用计数
        pass
```

注意：模拟器只用于理解资源管理逻辑，不等于生产级 GPU KV Cache 或 PagedAttention Kernel。

## Day 15：Continuous Batching 与 Scheduler

- [ ] **学习内容**
  - Static Batching、Dynamic Batching、Continuous Batching。
  - Request Queue、FCFS、Token Budget。
  - Waiting / Running 请求、Request Preemption。
- [ ] **代码实验**
  1. 创建不同输入长度、输出长度、到达时刻的模拟请求。
  2. 实现静态 Batch 基准和连续调度策略。
  3. 限制每个调度 Step 的 Token Budget。
  4. 在请求结束后释放 Block、动态加入新请求。
  5. 比较等待时间、完成时间及模拟调度资源利用率。
- [ ] **源码阅读：** `vllm/v1/core/sched/scheduler.py`；关注请求入队、预算分配、KV Cache 不足和抢占逻辑。
- [ ] **产出：** Scheduler 模拟器和调度策略对比。
- [ ] **求职：** 开始准备和投递首批匹配岗位。

## Day 16：推理性能 Benchmark

- [ ] **学习内容：** TTFT、TPOT、ITL、Throughput、P50/P95、Peak VRAM。
- [ ] **代码实验**
  1. 使用 `vllm bench serve` 建立在线 Benchmark；运行 `--help` 确认本地版本参数。
  2. 固定模型、精度和软硬件版本。
  3. 选择并发 1/2/4/8、输入 256/512/1024 tokens、输出 128/256 tokens 中有代表性的 4～6 组进行测试。
  4. 预热并重复测试，记录原始数据。
- [ ] **阅读：** vLLM Benchmark CLI 文档。
- [ ] **产出：** 标准化测试脚本、CSV 和第一份性能图表。

| 指标 | 含义 |
| --- | --- |
| TTFT | 请求发出至收到首 Token 的时间 |
| TPOT | 首 Token 之后的平均每输出 Token 时间 |
| ITL | 相邻输出 Token 的时间间隔 |
| Throughput | 单位时间内处理的请求数或 Token 数，明确计算口径 |
| P50 / P95 | 指标的中位数和 95 分位数 |
| Peak VRAM | GPU 峰值显存占用 |

## Day 17：并发与吞吐优化

- [ ] **学习内容**
  - 并发量、Batch Size、TTFT、吞吐量间的关系。
  - GPU 利用率、CPU 调度开销、KV Cache 占用。
- [ ] **代码实验**
  1. 固定模型、输入和输出长度，逐渐增加并发量。
  2. 记录输出 tokens/s、平均 TTFT、P95 TTFT、TPOT、GPU 利用率和 KV Cache 使用情况。
  3. 分析吞吐饱和点、尾延迟恶化、排队、抢占。
  4. 验证可能的瓶颈，不要仅凭 GPU 利用率下结论。
- [ ] **源码阅读：** Scheduler Token Budget 与批处理配置。
- [ ] **产出：** 并发-吞吐曲线、并发-P95 延迟曲线及分析。

## Day 18：KV Cache 与显存优化

- [ ] **学习内容**
  - KV Cache 显存计算、GQA、长上下文、Prefix Caching。
  - Block 使用情况、缓存命中及其对 TTFT 的影响。
- [ ] **代码实验**
  1. 比较不同 Prompt 长度。
  2. 比较不同并发数。
  3. 用重复前缀与不重复前缀测试 Prefix Caching 开启/关闭的影响，区分冷缓存与热缓存。
  4. 记录 vLLM 缓存使用率和可用 Block 数，而不只看 nvidia-smi（框架可能预分配缓存）。
- [ ] **源码阅读：** KV Cache Manager、Block Pool、Prefix Cache。
- [ ] **产出：** KV Cache 显存分析与 Prefix Caching 性能报告。

## Day 19：量化与推理精度

- [ ] **学习内容**
  - 权重量化与 KV Cache 量化的区别。
  - FP16/BF16、INT8/INT4、AWQ/GPTQ、FP8 KV Cache。
  - 量化误差、GPU 与 Kernel 支持限制。
- [ ] **代码实验**
  1. 根据 GPU 和模型兼容性选择一种可用量化模型。
  2. 对比相同基础模型的原始精度与量化精度。
  3. 测量权重/运行时显存、吞吐、TTFT、TPOT。
  4. 用固定样本进行输出质量对比，注明样本数量和评价局限。
- [ ] **阅读：** vLLM Quantization 与对应模型说明；有时间选读相应 AWQ/GPTQ 论文。
- [ ] **产出：** 量化性能和精度对比报告。

### 阶段验收

能够跟踪 vLLM 一次在线请求的生命周期，解释 PagedAttention、KV Cache、Dynamic Token Budget 与 Continuous Batching，并使用真实测试结果说明吞吐量与延迟的变化。

---

# 第四阶段：Day 20～25｜算子优化、Profiling 与分布式推理

目标：建立 GPU Kernel 优化的实验方法，具备分布式推理的基础实践能力。

## Day 20：Triton Softmax 进阶

- [ ] **学习：** 算子融合、访存量、Reduction、数值稳定性。
- [ ] **实验：** 完善 Fused Softmax，在不同 Shape 和 dtype 下验证正确性并与 PyTorch 对比；区分融合带来的收益和基线选择的影响。
- [ ] **阅读：** Triton Fused Softmax 教程。
- [ ] **产出：** Softmax Benchmark 与正确性测试。

## Day 21：Triton MatMul

- [ ] **学习：** 分块矩阵乘法、数据复用、BLOCK_M/N/K、Warp。
- [ ] **实验：** 实现 Triton MatMul，改变分块参数，对比 PyTorch 矩阵乘法；验证数值误差。
- [ ] **阅读：** Triton Matrix Multiplication 教程。
- [ ] **产出：** Triton MatMul 代码及分块配置性能表。

## Day 22：Kernel 性能优化

- [ ] **学习：** 内存访问、Warp 数量、Block Size、计算与访存瓶颈、Occupancy 与资源限制。
- [ ] **实验：** 选定一个 Kernel，比较不同参数；测量延迟及有效带宽，并解释差异。
- [ ] **阅读：** CUDA Best Practices；选读 FlashAttention 中的 IO-aware 思路。
- [ ] **产出：** 参数优化前后的数据与分析报告。

## Day 23：Nsight Systems 与模型推理 Profiling

- [ ] **学习：** CPU/GPU 时间线、CUDA API、Kernel Launch、Stream、GPU 空闲间隙。
- [ ] **实验：** 对短时模型推理或服务请求进行 Profiling，对比不同输入长度、并发场景；定位典型热点。必要时用 PyTorch Profiler 辅助分析。
- [ ] **阅读：** Nsight Systems User Guide、PyTorch Profiler。
- [ ] **产出：** Profiling 截图或 trace 及瓶颈解释。

## Day 24：Tensor Parallelism

- [ ] **学习：** DP、TP、PP、EP 的区别；权重切分；AllReduce、AllGather、ReduceScatter。
- [ ] **实验：** 如果实验室有两张合适的 GPU，使用 PyTorch Distributed 实现双进程 NCCL AllReduce，再尝试 TP=2 的模型推理。只有单卡时可用 CPU Gloo 理解 collective，并模拟 TP 权重切分。
- [ ] **阅读：** PyTorch Distributed，vLLM 并行配置文档。
- [ ] **产出：** TP / 分布式基本实验及通信示意图。

## Day 25：分布式推理与通信性能

- [ ] **学习：** PCIe、NVLink、NCCL、GPU 拓扑、通信与计算的权衡。
- [ ] **实验：** 在硬件允许的情况下比较同一模型 TP=1 和 TP=2 的吞吐与延迟，并记录 GPU 拓扑及显存变化；单卡无法完成实际多卡 NCCL 性能测试时，整理原理和限制，不虚构测试数据。
- [ ] **阅读：** NCCL 文档、vLLM Distributed Serving / Parallelism 文档。
- [ ] **产出：** 单卡与多卡性能分析（或明确标注的理论分析）。

### GPU 优化的标准流程

1. 用 PyTorch 建立正确性基准，验证数值结果。
2. 固定输入尺寸、dtype、硬件和测试条件，建立性能基准。
3. 通过 Profiling 分析计算、访存或 Kernel Launch 开销。
4. 尝试融合、分块、减少访存、调整 Warp。
5. 重新验证正确性并测量延迟、吞吐量等指标。

不要求一个月写出比 cuBLAS 更快的 MatMul；目标是能够正确编写 Kernel、测量性能，并解释其瓶颈。

---

# 第五阶段：Day 26～30｜项目整合、技术报告、面试准备

## Day 26：项目工程化

- [ ] 整理代码、配置、脚本、依赖和目录结构。
- [ ] 统一压测接口、数据格式与日志。
- [ ] 编写 README 和可复现的实验运行说明。
- [ ] 检查输入参数、错误处理、请求超时。
- [ ] **产出：** 可运行的 LLM Inference Performance Lab 仓库。

## Day 27：最终优化实验

- [ ] 从调度参数、Prefix Caching、量化、KV Cache 参数、Triton Kernel 中选择最有价值的两个方向。
- [ ] 提出明确假设，设计对照实验。
- [ ] 在相同测试条件下重复测量优化前后性能。
- [ ] 记录收益、成本、局限性；若没有加速也要解释实验结果。
- [ ] **产出：** Baseline vs Optimized 对比报告。

## Day 28：性能可视化与分析

- [ ] 整理全部真实测试数据。
- [ ] 绘制并发-吞吐曲线、并发-P95 延迟曲线、上下文长度-缓存占用曲线、量化对比图。
- [ ] 记录模型版本、测试硬件、软件版本、数据类型、输入输出长度、并发量、预热次数和重复次数。
- [ ] 检查统计口径与可复现性。
- [ ] **产出：** 性能图表与完整 Benchmark 分析。

## Day 29：源码复盘与简历项目

- [ ] 总结 vLLM 请求执行流程。
- [ ] 总结 PagedAttention、KV Cache、Scheduler 的核心机制。
- [ ] 准备性能瓶颈分析方法的口头讲解。
- [ ] 整理 5～8 页技术报告（Markdown 也可）。
- [ ] 准备简历项目描述，区分自己的工作与框架已有实现。
- [ ] **产出：** 技术报告、架构图、简历项目条目。

## Day 30：模拟面试与投递

- [ ] C++、Linux / 操作系统、CUDA 高频题。
- [ ] vLLM、PagedAttention、推理性能分析题。
- [ ] 进行一次模拟项目讲解与追问。
- [ ] 完善 Git 仓库和简历，投递 5～10 个匹配岗位。
- [ ] **产出：** 面试问题清单、投递记录、后续学习计划。

---

# 4. 硬件及环境要求

优先使用实验室 NVIDIA GPU，不必为了找实习购买昂贵工作站。

| 项目 | 基础可用 | 推荐 |
| --- | --- | --- |
| GPU | 12～16GB NVIDIA GPU（使用小模型或量化模型） | 单张 NVIDIA 24GB 或以上 |
| CPU | 8 核左右 | 16 核以上 |
| 内存 | 32GB | 64GB |
| 磁盘 | 500GB SSD | 1TB NVMe SSD |
| 系统 | Linux | Ubuntu 22.04/24.04 或实验室现有 Linux |
| 多卡 | 非必需 | 2 张可用 GPU，便于 TP/NCCL 实验 |

- 24GB（如 RTX 3090/4090）：适合单卡推理、CUDA、Triton、KV Cache 和性能测试。
- 40～80GB（如 A100、A6000、L40S）：适合长上下文、较大模型、更高并发。
- H100 或同级硬件：可进一步探索 FP8 和更复杂的推理优化。
- 多卡：如有条件，检查 GPU 间 PCIe/NVLink 拓扑，完成 TP=2 和 NCCL 实验。
- Mac / 无 NVIDIA GPU 的本地电脑：可进行源码阅读、C++、CPU 模拟、编写实验脚本；实际 CUDA/NCCL GPU 实验在实验室服务器上完成。

## Day 1 环境检查命令

```bash
nvidia-smi
nvidia-smi topo -m
which nvcc
nvcc --version
lscpu
free -h
df -h
python --version
```

```python
import torch

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    prop = torch.cuda.get_device_properties(i)
    print(i, prop.name, prop.total_memory / 1024**3, "GiB")
    print("compute capability:", torch.cuda.get_device_capability(i))
```

共享服务器请使用已有独立环境（例如 infraLearning）或建立专用 vLLM 环境；不要未经允许更改系统驱动、CUDA 或占用他人的 GPU。记录依赖版本；软件兼容性以 GPU 型号、驱动和所选 vLLM/PyTorch 版本为准。

## 根据显存选择模型

| GPU 显存 | 推荐模型实验 |
| --- | --- |
| 12GB | 1B～3B、小模型 |
| 16GB | 1B～3B BF16 或合适的量化 7B |
| 24GB | 7B/8B BF16，限制上下文和并发，必要时量化 |
| 48GB | 7B/14B、长上下文与更多并发 |
| 80GB | 更大模型、长上下文、高并发 |

权重显存粗略估算：参数量 × 每个参数的字节数（FP16/BF16 为 2 字节）。

| 模型规模 | FP16/BF16 理论权重 | INT4 理论权重 |
| --- | --- | --- |
| 7B | 约 14 GB | 约 3.5 GB |
| 8B | 约 16 GB | 约 4 GB |
| 14B | 约 28 GB | 约 7 GB |
| 32B | 约 64 GB | 约 16 GB |

实际显存还涉及量化尺度、KV Cache、激活、运行时工作区等。模型能加载并不意味着可以承受长上下文或高并发。

标准非压缩 KV Cache 的粗略显存公式：

```text
M_KV = 2 × 层数 × KV Head 数 × Head Dim
         × 每个序列的 Token 数 × Batch Size × 每元素字节数
```

这里假设各序列等长、缓存未共享；不同模型可能有特殊缓存结构。变长请求应根据缓存的实际 Token 数计算，且需要考虑 Block 对齐、缓存共享和预分配。

---

# 5. 最终项目：LLM Inference Performance Lab

**中文名称：大模型高性能推理服务与性能优化实验平台。**

## 项目模块

1. vLLM 推理服务（模型加载、在线请求、流式输出）。
2. 可配置的并发 Benchmark 工具。
3. KV Cache Block Manager 与 Scheduler 教学模拟器。
4. CUDA / Triton Kernel 实验。
5. 性能分析、可视化和技术报告。

## 建议目录结构

```text
llm-inference-lab/
├── README.md
├── docs/
│   ├── environment.md
│   ├── architecture.md
│   └── benchmark_report.md
├── serving/
│   ├── server.py
│   └── config.yaml
├── benchmark/
│   ├── client.py
│   ├── workload.py
│   └── metrics.py
├── kv_cache/
│   ├── block_manager.py
│   └── scheduler.py
├── kernels/
│   ├── softmax.py
│   └── matmul.py
├── profiling/
│   └── analysis.md
├── scripts/
│   ├── start.sh
│   └── benchmark.sh
├── tests/
└── results/
    ├── baseline.csv
    └── optimized.csv
```

## 六组核心实验

| 编号 | 实验 | 证明的能力 |
| --- | --- | --- |
| E1 | Transformers vs vLLM | 推理框架理解 |
| E2 | 不同并发量下的吞吐与延迟 | 调度和系统性能分析 |
| E3 | 不同上下文长度下的 KV Cache | 显存管理 |
| E4 | Prefix Caching 开启/关闭 | 缓存复用机制 |
| E5 | FP16/BF16 与量化推理对比 | 推理优化 |
| E6 | Triton Softmax 优化 | GPU Kernel 开发 |

多卡 TP 和 Nsight Systems Profiling 也可作为扩展实验。注意 E1 应尽可能使用相同模型、精度、Token 数和统计口径；如果一方存在额外 HTTP/排队开销，应说明差异。模拟器结果只标注为模拟数据。

## 每组实验报告模板

- 实验目的：
- 性能假设：
- 硬件、模型、软件版本：
- 固定参数 / 变化参数：
- Baseline：
- 预热与重复次数：
- 原始数据保存位置：
- 结果图表：
- 瓶颈证据：
- 结论及局限：

### Benchmark 规范

- 使用固定的模型版本、dtype、Tokenizer、输入/输出长度与并发设置。
- 固定随机种子或固定工作负载，并记录实际输出 Token 数。
- 预热后重复测试；条件允许时每组至少 3 次。
- GPU 微基准使用 CUDA Event 或可靠 Benchmark 工具，正确处理 GPU 异步执行。
- 服务端到端延迟在客户端计时；区分网络、排队与模型执行时间。
- 分清 TTFT、TPOT、ITL，报告 P50/P95 及吞吐的具体口径。
- 区分冷缓存/热缓存，防止 Prefix Caching 扭曲结论。
- 避免共享 GPU 上其他任务导致干扰；注明无法隔离的情况。
- 不编造性能提升比例；保留真实原始结果，负结果也有价值。

## 简历项目描述模板（完成后填写）

**LLM 高性能推理服务与性能优化**  
技术栈：Python、C++、PyTorch、CUDA、Triton、vLLM、Linux。

- 基于 vLLM 构建大模型推理服务，梳理 API Server、Engine Core、Scheduler、GPU Worker 的完整请求执行链路。
- 实现简化 KV Cache Block Manager 与动态调度模拟器，研究 Block Allocation、Prefix Sharing 及 Continuous Batching。
- 构建可配置 Benchmark，分析不同并发、输入输出长度下的 TTFT、TPOT、吞吐及缓存占用。
- 使用 Triton 实现 GPU 算子，通过 PyTorch Profiler、Nsight Systems 定位执行瓶颈，并用可复现的实验验证优化效果。

只有实际完成对应任务才写入简历。量化指标必须来自真实实验。

---

# 6. 面试备战重点

| 优先级 | 模块 | 掌握要求 |
| --- | --- | --- |
| P0 | C++、OS | 内存管理、RAII、智能指针、线程、锁、虚拟内存 |
| P0 | 模型推理 | Attention、Prefill、Decode、KV Cache、显存计算 |
| P0 | vLLM | 请求路径、PagedAttention、Continuous Batching、Scheduler |
| P0 | 性能 | TTFT、TPOT、P95、吞吐、Benchmark、Profiling |
| P1 | CUDA | SM、Warp、Block、内存层次、Stream、合并访存 |
| P1 | Triton | Vector Add、Softmax、MatMul 基础 |
| P1 | 分布式 | DP、TP、PP、EP、NCCL、AllReduce |
| P2 | 工程化及训练框架 | Docker、监控、Kubernetes、FSDP、Megatron 等基础概念 |

### 高频自测题

1. RAII 和智能指针解决什么问题？shared_ptr 的引用计数如何工作？
2. 如何实现一个可靠的线程池？如何避免竞态条件和死锁？
3. 什么是虚拟内存、Page Fault 和伪共享？
4. CPU 与 GPU 的执行方式有什么区别？ SM、Warp、Block 如何对应？
5. 为什么需要 Shared Memory？什么是合并访存？
6. CUDA Stream 和 CUDA Event 的作用是什么？
7. 如何判断一个 Kernel 是计算瓶颈、访存瓶颈还是启动开销主导？
8. Q、K、V 各代表什么？Prefill 和 Decode 有什么差别？
9. KV Cache 为什么能加速推理？如何计算它的显存占用？
10. PagedAttention 解决了怎样的显存管理问题？
11. Continuous Batching 为什么可能提高吞吐量？
12. vLLM 中一次请求如何经过 API Server、Scheduler、GPU Worker？
13. Prefix Caching 在什么请求分布下有收益？
14. TTFT、TPOT、ITL、吞吐量有什么区别？
15. 如何科学分析吞吐增加但 P95 延迟恶化的现象？
16. 量化是否一定加速？为什么？
17. Tensor Parallelism 如何切分权重？为什么需要通信？
18. 多卡推理是否一定比单卡快？如何测量通信开销？
19. 如果 GPU 利用率低，怎样通过 Profiling 定位瓶颈？
20. 你的项目中最有价值的实验是什么？优化方案及局限是什么？

# 7. 月度验收清单

- [ ] 第 1 周：能写小型 C++ 工程，理解 GPU 执行层级及 CUDA 基本编程。
- [ ] Day 10：能解释 Transformer 推理与 KV Cache，并完成 CUDA/Triton 基础实验。
- [ ] Day 15：完成 vLLM 部署、源码调用链分析、Block Manager 和 Scheduler 模拟器，开始投递。
- [ ] Day 19：获得推理调度、缓存、量化的实验数据。
- [ ] Day 25：完成 Triton、Profiler 和条件允许的多卡实验。
- [ ] Day 30：完成完整仓库、README、Benchmark、架构图、技术报告和简历。

最终重点不是一个月学完所有 AI Infra，而是让你能把已有的大模型算法优势转变为 **模型理解 + GPU 执行 + 系统调度 + 真实性能分析** 的交叉能力，并拿出一个能够经受面试官追问的工程项目。
