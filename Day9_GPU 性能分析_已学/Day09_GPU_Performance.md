# Day 9｜GPU 性能分析

**今天的目标**　看到一段很慢的推理，能说出时间花在哪里、有什么证据、下一步用什么实验验证。先研究一次 `z = x + y`，再把方法迁移到 Transformer 的线性层和 Attention。

## 1. 从一行 PyTorch 代码走到 GPU

设 x、y 是同一张 NVIDIA GPU 上连续的 FP32 张量，采用 PyTorch eager 模式。为方便分析，假设这次加法只产生一个 Kernel。

| 观察位置 | 发生什么 | 可以调查的问题 |
|---|---|---|
| CPU 上的 Python / PyTorch | 选择算子实现，准备参数和输出 | 两次提交之间 CPU 做了什么？ |
| CPU 上的 CUDA API | 通过 Runtime 或 Driver API 提交工作 | 一次提交本身花了多少 CPU 时间？ |
| CUDA Stream | 维护执行顺序及依赖 | 前面的工作有没有完成？ |
| GPU 上的 SM | 运行 Block 中的 Warp，执行加载、加法、写回 | 访存是否集中？算力或带宽用得如何？ |

Stream 是逻辑上的命令序列。Grid、Block、Thread 描述一个 Kernel 内部的工作分解。Block 分配到 SM，Warp 是 SM 上调度和执行线程的基本分组。Stream 不独占 SM，也没有“一条流对应一个 Warp”的映射。

### 1.1 Kernel Launch Overhead

即使只算几个数，CPU 仍要组织并提交命令，GPU 也要接收并开始调度执行。CUDA 的普通 Kernel Launch 对主机通常是异步的。CPU 可以在 GPU 执行 A 时提前提交 B。框架调度、CUDA API 本身、排队、GPU 执行要分开看。

下面是一个虚构的单流时间线，单位为微秒。假设只有这条流有工作。

| 事件 | 起点 | 终点 | 时长 |
|---|---:|---:|---:|
| GPU 执行 A | 0 | 20 | 20 |
| CPU 调用启动 B 的 API | 3 | 6 | 3 |
| GPU 执行 B | 20 | 24 | 4 |
| CPU 调用启动 C 的 API | 30 | 33 | 3 |
| GPU 执行 C | 34 | 38 | 4 |

- B 的 CPU API 时长为 3 μs，按 API 开始到 GPU 开始的口径，启动延迟为 17 μs，执行为 4 μs。A 和 B 之间没有空隙。把 17 μs 全部当作可消除开销，会高估收益。
- C 的启动延迟仅 4 μs，B 结束到 C 开始却有 10 μs 空隙。其中 6 μs 发生在 CPU 调用启动 C 的 API 之前。先看 CPU 在做计算、等数据还是被同步阻塞。
- 一批短 Kernel 若每隔 6 μs 才能提交一个，而 GPU 每个只需 2 μs，稳态下就可能每次有约 4 μs 的空隙。若执行需 20 μs，提交常能被隐藏。这里忽略额外依赖和首尾开销。

### 1.2 如何计时

| 方法 | 适合测什么 | 注意事项 |
|---|---|---|
| Python 计时，未等待 GPU | 主机调用返回耗时 | 可能包括框架、内存分配、隐式同步，无法直接得到 Kernel 时长 |
| 预热后，开始前和结束时等待 GPU，用 perf_counter | 整批操作的墙钟时间 | 除以次数得到稳态均摊时间，与逐请求同步延迟不同 |
| 在同一条流上记录一对 CUDA Event | GPU 时间轴上的区间跨度 | 区间可包含等待与空白。多流要先建立起点和终点依赖 |
| Nsight Systems | CPU API、GPU Kernel 与拷贝的起止关系 | 跟踪有开销，速度对比请另跑一次无跟踪基线 |

不要把 CPU API 时间、GPU 执行时间和 CPU 的同步等待直接相加。它们可能覆盖同一段时间。预热要排除首次 CUDA 初始化、库初始化和 Triton 首次编译。

### 1.3 三种常见改法

- **算子融合**。FP32 的 `out = a*b+c` 若分两步，第一步读取 a、b 并写 tmp，第二步读取 tmp、c 并写 out，合计每元素 24 B。若在一个 Kernel 内用寄存器保留中间值，只需读 a、b、c 和写 out，合计 16 B。少一次启动，逻辑流量减少三分之一。缓存、寄存器压力等会改变实际收益。
- **CUDA Graphs**。对可捕获且反复执行的工作，重放时以一次图提交减少 CPU 逐项调度。图内可以仍有多个 Kernel。留意形状、控制流、内存地址等捕获条件。
- **减少不必要的主机等待**。例如每次迭代都读取 CUDA 标量的 `.item()` 可能让 CPU 等待 GPU。若结果决定下一步控制流，就要保留正确依赖或重新设计流程。

## 2. Memory Coalescing｜合并访存

给定一条全局内存加载指令，考察同一 Warp 中活跃线程要读的地址集合。对计算能力 6.0 及以上的常见 NVIDIA GPU，可用这些地址覆盖多少个对齐的 32 B 扇区（sector）来理解合并效果。

假设首地址按 32 B 对齐，32 个线程全部活跃，每个线程读一个不同的 float，lane 为 0 到 31。每个扇区可容纳 8 个 float，整条指令的有效需求是 128 B。

| 访问位置 | 扇区数 | 覆盖字节 | 有效比例 |
|---|---:|---:|---:|
| x[lane] | 4 | 128 B | 100% |
| x[31-lane] | 4 | 128 B | 100% |
| x[lane+1] | 5 | 160 B | 80% |
| x[2*lane] | 8 | 256 B | 50% |
| x[8*lane] | 32 | 1024 B | 12.5% |

自己算一遍。对第 i 个 float，扇区编号为 floor(i/8)。列出 32 个编号，去重计数即可。倒序仍在同四个扇区，偏移一个元素却跨越了第五个扇区。扇区请求量和实际 DRAM 流量可能不同，例如相邻 Warp 可能复用缓存。32 个扇区也不能直接推出整个 Kernel 慢 8 倍。

### 2.1 在代码中识别

行主序二维矩阵，令 blockDim.x 为 32，同一 Warp 的线程具有相同的 ty 和连续的 tx，省略边界处理。

```cpp
int tx = threadIdx.x, ty = threadIdx.y;
float a = A[ty * width + tx];  // lane 相邻时，列相邻
float b = A[tx * width + ty];  // lane 相邻时，地址相隔 width 个元素
```

矩阵转置时，即便读取连续，直接交换行列后写出也可能分散。经典做法是先按连续方式读入共享内存中的小块（tile），在 Block 内同步，再换一种线程映射连续写出。共享内存的 bank conflict 是另一个要单独检查的问题。

```python
# Triton Kernel 内部，假设 x 的逻辑长度为 n
offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
v = tl.load(x_ptr + offs * stride, mask=offs < n, other=0.0)
```

stride 以元素为单位。stride=1 给出连续逻辑地址，stride=8 给出跨步地址。确保底层存储足够长。tl.arange 创建的是逻辑索引向量，编译器决定如何分配到线程，BLOCK 不等于 CUDA 线程数。理解访存要继续看物理地址和生成的指令。

PyTorch 中可用 `x.shape, x.stride(), x.is_contiguous()` 观察布局。转置视图可能由后续算子沿紧凑维度遍历。调用 `.contiguous()` 可能产生整份拷贝，需将拷贝也计入端到端时间。

## 3. Compute Bound 与 Memory Bound

想象把算力提升一倍，带宽不变。若时间几乎不变，算力可能不是主要限制。先用 Roofline 模型估计哪种资源更紧张，再用测量验证。

设 F 是 FLOP 数，Q 是所研究的内存层级传输的字节数，P 是对应精度和指令路径的峰值 FLOP/s，B 是该层级带宽上限（B/s）。一次乘加通常计 2 FLOP。

- 算术强度 AI = F / Q，单位 FLOP/B。
- 理想时间下界 T ≥ max(F/P, Q/B)。计算与搬运可以重叠。
- 性能上界 = min(P, AI × B)。两条上界相交于 AI = P/B。
- 左侧更受带宽上限约束，右侧更受计算上限约束。实际表现还可能受并行度不足、依赖、访存延迟、同步或调度影响。

### 3.1 向量加法

FP32 的 `z = x + y` 每元素有 1 次加法、2 次读和 1 次写。假设流式访问，按逻辑字节估计，AI = 1/12 ≈ 0.083 FLOP/B。以假设的 FP32 峰值 20 TFLOP/s、显存带宽 1 TB/s 为例，转折点为 20 FLOP/B。

对一千万个元素，理论计算时间至少 0.5 μs，若全部 120 MB 流量通过显存，搬运至少 120 μs。若实测一轮 150 μs，有效带宽为 120 MB / 150 μs = 800 GB/s。这里用十进制单位。数据能留在 L2 时，这个有效带宽可能超过显存标称带宽，应检查缓存和实测 DRAM 流量。

小向量即便 AI 相同，仍可能主要受启动和并行度限制。带宽没跑满也可能在等内存，例如大量依赖前一次结果的随机读取无法同时发出足够多的请求。

### 3.2 为什么推理的 Prefill 和 Decode 不一样

令 X 为 M×K，W 为 K×N，输出为 M×N。假设输入、权重、输出是 FP16，每个元素在显存侧只读或写一次，没有额外中间结果。

```text
F ≈ 2MKN
Q ≈ 2(MK + KN + MN)
AI ≈ MKN / (MK + KN + MN)
```

对 K=N=4096，权重约 32 MiB，AI ≈ 4096M/(4096+2M)。

| M（这次线性层共同处理的 token 行数） | 理想 AI（FLOP/B） | 直觉 |
|---:|---:|---|
| 1 | 1.00 | 权重读一遍，只服务一行 |
| 32 | 31.51 | 同一组权重有更多复用机会 |
| 1024 | 682.67 | 大矩阵乘可能充分使用 Tensor Core |

Prefill 往往同时处理较多 prompt token，线性层更可能受到算力限制。普通自回归 Decode 每个活跃序列每步通常贡献一行，小批量时更容易受读权重限制。长上下文的 Decode Attention 还可能主要受读取 KV Cache 限制。增大并发常可提高吞吐，但需要同时复测首 token 延迟和相邻 token 延迟。这里比较 FP16 运算必须换用对应峰值，不能套用前面的 FP32 转折点。

### 3.3 验证假设

先用 Nsight Systems 找关键路径上的耗时 Kernel，再用 Nsight Compute 看 Roofline、Memory Workload Analysis、DRAM 吞吐、L2 命中率、各类指令吞吐与 Warp 等待原因。如果计算、带宽都低，检查 Grid 是否太小、资源占用、依赖及访存延迟。单一 GPU 利用率或 Occupancy 不能完成分类。

## 4. CUDA Stream｜把依赖说清楚

同一流中，普通操作按顺序执行。不同流中的独立工作有机会重叠。主机异步返回和设备并发执行是两件事。传统默认流可能引入隐式同步，应查清所用流的语义。

| 接口 | 谁在等 | 等哪些工作 |
|---|---|---|
| torch.cuda.synchronize() | CPU | 当前设备上此前提交到所有流的工作 |
| s.synchronize() | CPU | 流 s 此前的工作 |
| event.synchronize() | CPU | 该事件完成 |
| s.wait_stream(t) | s 中后续工作 | 调用时 t 已提交的工作 |
| s.wait_event(e) | s 中后续工作 | 事件 e 标记的位置 |
| tensor.record_stream(s) | 没有执行屏障 | 告诉缓存分配器张量存储正在流 s 上使用 |

### 4.1 两个独立分支再汇合

```python
import torch

main = torch.cuda.current_stream()
side = torch.cuda.Stream()
x = torch.randn(1024, 1024, device="cuda")
y = torch.randn_like(x)
side.wait_stream(main)       # 确保输入已准备好
with torch.cuda.stream(side):
    q = y @ y
p = x @ x                   # 允许两个矩阵乘重叠
main.wait_stream(side)       # 在用 q 之前建立依赖
z = p + q
q.record_stream(main)        # q 在 side 分配，又被 main 使用
```

示例保持 x、y 的引用，且 main 在释放和复用其输入前已接回 side。若在主流提交 p 之后才让 side 等主流，就会把两个分支串行化。若一个矩阵乘已占满 GPU，双流还可能因为额外调度而变慢。

### 4.2 拷贝和计算

可以在计算第 i 批的同时用另一条流预取第 i+1 批。常见条件包括可并发拷贝与计算的设备、固定页主机内存、异步拷贝和独立缓冲区。计算前等输入拷贝完成，复用缓冲区前等旧的读写完成。若拷贝 2 ms、计算 5 ms，理想稳态每批从 7 ms 降至 5 ms，首尾还需填充和排空。PCIe 上的主机到设备拷贝和 Kernel 内的显存读写要分开看。

## 5. Nsight Systems｜实验与读图

在实验室的 NVIDIA 服务器上使用 CUDA 版 PyTorch。先记录显卡型号、PyTorch 版本和其他进程负载。配套脚本使用 eager 模式、预分配输出、预热、五轮中位数和结果校验。无需编译自定义 CUDA 扩展。

```bash
conda activate infraLearning
nvidia-smi
python day09_gpu.py
nsys --version
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o day09 python day09_gpu.py --trace
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum day09.nsys-rep
```

若只看某组，可在 Python 脚本名后加 `--case launch`、`--case stride`、`--case fusion` 或 `--case streams`。输出文件已存在时换一个 -o 名称。没有 nsys 也能先做第一遍计时。

### 5.1 四组实验怎么读

| NVTX 标签 | 唯一希望比较的变化 | 在时间线上找什么 |
|---|---|---|
| tiny_queued / tiny_sync_each | 200 次小加法，整批等待或逐次等待 | 每次同步有没有让 GPU 出现空白？这组测同步代价，不能当成纯 Launch 开销 |
| add_stride_1 / 2 / 8 | 输入 a 的步长变化，b 和输出连续，元素数不变 | 看有效带宽与单次时长。工作集、缓存及索引实现也会变化，需用 ncu 再确认扇区 |
| two_ops / addcmul | 同一个乘加表达式，比较两步和组合算子 | 小规模与大规模分别数 Kernel。核实本机实现是否融合，并检查中间张量流量 |
| one_stream / two_streams | 两个独立矩阵乘再相加 | 两条流的矩形是否在水平方向重叠？总跨度是否缩短？ |

wall 和 event 的单位都是每次迭代的微秒。前者是主机计时到末事件完成，后者是流上两事件间隔。两者之差没有“纯启动时间”的含义。useful 是用逻辑读写字节除以事件跨度算出的有效带宽。

### 5.2 在 GUI 中分五步

1. 打开 day09.nsys-rep，展开进程下的 NVTX、CUDA API，以及 GPU 下的 CUDA、Stream、Kernels、Memory 等轨道。不同版本名称略有差异。
2. 选择感兴趣的 NVTX 区间并放大到能区分单个 Kernel 的程度。脚本的标签包含末尾等待。一般 NVTX 主机区间本身不保证 GPU 工作已完成。
3. 在所有相关流上找忙碌和空白，点击某个 Kernel，借助关联高亮或 Correlation ID 找到 CPU 启动调用。一个流空白时其他流仍可能忙。
4. 如果提交很晚，向前看 CPU 活动与同步。如果提交很早，查前序 Kernel、事件依赖、拷贝与资源竞争。如果 GPU 一直忙，就定位累计耗时高且影响端到端时间的部分。
5. 一次只改一个主要因素，确认输出正确，然后无跟踪复测。统计表中的 Kernel 占比以所统计的 Kernel 累计时长为分母。多流重叠时累计时长可能大于墙钟时间。脚本的全程汇总还包括初始化、预热和校验。

## 6. 复习与面试

- **为什么 GPU 利用率高却很慢？** 有 Kernel 在运行不代表算术单元或带宽已经饱和。检查执行跨度、流量、吞吐和等待。
- **为什么换了更快的 GPU，小 batch 的生成速度不成比例提升？** 先对比带宽、每 token 读取量和 CPU 提交节奏。只有计算受限的部分会充分受益于新增算力。
- **如何描述一次优化？** 说明硬件和输入形状，给出基线，指出时间线证据，解释改动和正确性校验，再报告端到端结果与适用范围。

实验记录建议保留 GPU 型号、形状、dtype、前后耗时、Kernel 数、空隙、一个可能的混杂因素，以及下一步验证方式。文中所有时长均为教学假设，脚本需在实际 GPU 上运行。

## 官方资料

- [NVIDIA 讲解启动延迟与时间线，重点读 Figure 1](https://developer.nvidia.com/blog/understanding-the-visualization-of-overhead-and-latency-in-nsight-systems/)
- [CUDA Best Practices Guide，查找 Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
- [Triton 向量加法教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
- [NVIDIA 深度学习性能基础](https://docs.nvidia.com/deeplearning/performance/dl-performance-getting-started/index.html)
- [PyTorch CUDA 语义，查找 CUDA streams 与 CUDA graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Nsight Compute，查找 Roofline 与 Memory Workload Analysis](https://docs.nvidia.com/nsight-compute/NsightCompute/)
