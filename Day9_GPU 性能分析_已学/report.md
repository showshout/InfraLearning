# Day 9：GPU Kernel 性能分析报告

> 分析对象：Day 8 Triton Softmax（`Day8_Triton 入门/ex3.py`）
> 硬件：NVIDIA A100-SXM4-80GB（理论 HBM 带宽 2039 GB/s）
> 软件：PyTorch 2.8.0+cu128，Triton 3.4.0，Nsight Systems 2025.1.0（infraLearning 环境）
> 测试条件说明：实验期间集群 8 张 GPU 均被其他任务占满（利用率 96%~100%），所有计时存在多租户竞争噪声；本报告取 median 为主要指标，并注明关键噪声/离群值。实验 4 的 CPU 侧间隔在共享 CPU 上也存在抖动。

---

## 1. 实验总览

| 实验 | 目录 | 内容 | 主要产出 |
|---|---|---|---|
| 1 | `exp1_softmax_benchmark/` | 对 Day 8 Softmax 做 CUDA Event Benchmark | `benchmark.py`, `out/benchmark_results.*` |
| 2 | `exp2_tensor_shapes/` | 不同 Tensor Shape / dtype / 连续性扫描 | `sweep_shapes.py`, `out/shape_sweep.*`, `out/coalescing.csv` |
| 3 | `exp3_nsys_analysis/` | Nsight Systems 时间线与 NVTX / launch API 统计 | `profile_target.py`, `run_nsys.sh`, `summarize_nsys.py`, `out/softmax_profile.nsys-rep`, `out/nsys_summary.md` |
| 4 | `exp4_cpu_bottleneck/` | CPU 供给瓶颈观察 + CUDA Graph 对照 | `cpu_bottleneck.py`, `out/cpu_bottleneck.*` |

公共工具 `_common.py`：加载 Day 8 实现、CUDA Event 计时、逻辑流量/带宽换算、CSV/JSON/Markdown 输出。

### 复现命令
```bash
cd "Day9_GPU 性能分析"
PY=/home/niuxiang/miniconda3/envs/infraLearning/bin/python
export CUDA_VISIBLE_DEVICES=0

$PY exp1_softmax_benchmark/benchmark.py --shape 1024 1000 --dtype fp32
$PY exp2_tensor_shapes/sweep_shapes.py --warmup 3 --iters 20
bash exp3_nsys_analysis/run_nsys.sh
$PY exp4_cpu_bottleneck/cpu_bottleneck.py --iters 1000
```

---

## 2. 实验 1：Day 8 Softmax Benchmark

**方法**：预热 10 次后，逐次记录 CUDA Event，统计 50 次迭代的 median/min/mean/std；逻辑流量按 2 读 1 写（Day 8 实现为 online max/sum 一遍 + 写回再读一遍，共 3x 元素字节数）换算有效带宽。正确性 max error = 7.45e-9。

**结果（shape=(1024, 1000), fp32）**

| impl | median_ms | min_ms | mean_ms | std_ms | bw_3x (GB/s) | bw_2x (GB/s) | 占峰值带宽(3x) |
|---|---|---|---|---|---|---|---|
| `triton_day8` | 0.0102 | 0.0102 | 0.0107 | 0.0006 | 1200.0 | 800.0 | 58.9% |
| `torch_softmax` | 0.0123 | 0.0123 | 0.0127 | 0.0007 | 1000.0 | 666.7 | 49.0% |

- Day 8 Triton 比 PyTorch 快 **1.20x**。
- 逻辑数据量约 12.3 MB（3x），耗时 10.2us；数据可部分命中 A100 40MB L2，纯 HBM 峰值不是唯一上限。

---

## 3. 实验 2：不同 Tensor Shape

对 15 组 shape × {fp32, fp16} 测试（完整数据见 `exp2_tensor_shapes/out/shape_sweep.md`）。分类规则：实测 ≥ 理论显存时间的 50% 记为 `memory_bound`；否则若 M < 128 记为 `low_parallelism`；其余为 `launch_bound`。

**代表性结果**

| dtype | shape | triton_us | torch_us | torch/triton | triton BW (GB/s) | 瓶颈 |
|---|---|---|---|---|---|---|
| fp32 | (1, 128) | 7.2 | 7.2 | 1.00 | 0.2 | low_parallelism |
| fp32 | (1, 151936) | 112.6 | 68.6 | 0.61 | 16.2 | low_parallelism |
| fp32 | (64, 151936) | 164.9 | 134.1 | 0.81 | 707.8 | low_parallelism |
| fp32 | (128, 4096) | 9.2 | 11.3 | 1.22 | 682.7 | launch_bound |
| fp32 | (512, 8192) | 23.6 | 39.9 | 1.70 | 2137.0 | memory_bound |
| fp32 | (1024, 1000) | 10.2 | 12.3 | 1.20 | 1200.0 | memory_bound |
| fp32 | (4096, 4096) | 94.7 | 107.5 | 1.14 | 2125.5 | memory_bound |
| fp16 | (128, 4096) | 8.2 | 11.3 | 1.38 | 384.0 | launch_bound |
| fp16 | (512, 8192) | 17.4 | 36.9 | 2.12 | 1445.6 | memory_bound |
| fp16 | (4096, 4096) | 49.2 | 103.9 | 2.11 | 2048.0 | memory_bound |
| fp16 | (16384, 256) | 25.6 | 19.5 | 0.76 | 983.0 | launch_bound |

**Memory Coalescing 对照（shape=(2048, 4096), fp32）**

| layout | stride | triton_ms | torch_ms | triton BW (GB/s) |
|---|---|---|---|---|
| contiguous | (4096, 1) | 0.0532 | 0.0584 | 1890.5 |
| transposed（非连续） | (1, 2048) | 0.2181 | 0.1720 | 461.5 |

**结论**
1. **小 shape（<~20us）**：受 kernel launch 固定开销（约 6~10us）主导，带宽利用率极低，Triton/PyTorch 差异不大。
2. **大 shape**：进入 Memory Bound，Triton 多数情况下领先（1.1x~2.1x）。fp16 (4096,4096) 达到 2.11x 加速、2048 GB/s（接近峰值）。部分 shape 表观带宽 > 2039 GB/s，因为中间结果/输入可驻留 L2（40MB）。
3. **少行大列 shape（M 小、N 大）**：Day 8 每个 program 处理一行，program 数 = M，GPU 并行度不足；同时 N > 4096 时分块两遍循环，Triton 比 PyTorch 慢（0.61x~0.81x）。改进方向：split-N 两阶段归约、提高每行并行度/num_warps，或 `tl.arange` 覆盖整行（N≤64K 时）。
4. **非连续输入**：列方向 stride=2048 导致无法合并访存，延迟恶化 4.1x、带宽跌到 461 GB/s（约 24% 峰值），验证 Memory Coalescing 的重要性。
5. **非 2 次幂列数（N=1000）**：mask 有少量开销，但 (1024,1000) 仍达到 1200 GB/s。

---

## 4. 实验 3：Nsight Systems 分析

采集命令：`nsys profile --trace=cuda,nvtx ...`（通过 `run_nsys.sh` 自动调用 `infraLearning` 环境自带的 nsys）。时间线文件：`exp3_nsys_analysis/out/softmax_profile.nsys-rep`（`nsys-ui` 可打开）；摘要：`out/nsys_summary.md`。

**按 NVTX Range（20 iters/range）**

| range | kernel 数 | kernel avg (us) | cpu launch median (us) |
|---|---|---|---|
| triton_fp32_1024x1000 | 20 | 7.35 | 4.81 |
| torch_fp32_1024x1000 | 20 | 9.84 | 3.77 |
| triton_fp16_128x4096 | 20 | 5.49 | 4.74 |
| torch_fp16_128x4096 | 20 | 8.44 | 3.80 |
| triton_fp32_32x128 | 20 | 3.14 | 4.63 |
| torch_fp32_32x128 | 20 | 3.68 | 3.80 |

**按 Kernel 名称汇总**

| kernel | 次数 | avg_us | median_us | 归属 |
|---|---|---|---|---|
| `softmax_kernel` | 63 | 5.29 | 5.31 | Day 8 Triton（含 3 次 warmup） |
| `softmax_warp_forward` | 42 | 6.64 | 6.85 | PyTorch 小/中型 shape |
| `cunn_SoftMaxForwardReg` | 21 | 8.22 | 8.16 | PyTorch 大列 |
| `distribution_elementwise_grid_stride_kernel` | 3 | 8.74 | 9.34 | `torch.randn`（在 NVTX 正式段之前） |

**Launch API**

| api | 次数 | median_us | p90_us |
|---|---|---|---|
| `cuLaunchKernelEx`（Triton） | 63 | 5.29 | 7.28 |
| `cudaLaunchKernel_v7000`（PyTorch） | 66 | 4.27 | 7.88 |

**分析**
- 同一 shape 下 Triton kernel 均短于 PyTorch：1024x1000 fp32 为 7.35us vs 9.84us；128x4096 fp16 为 5.49us vs 8.44us；32x128 fp32 为 3.14us vs 3.68us。kernel 只有 3~10us。
- launch API 自身约 4~5us：Triton 用 driver API `cuLaunchKernelEx`，PyTorch 用 runtime API `cudaLaunchKernel`。
- 首次 `cudaLaunchKernel` 出现毫秒级（~19ms）max，是 warmup 阶段 CUDA 模块懒加载，属于一次性开销。
- **profiling 开销**：CUPTI 采集 + 共享 CPU 竞争会放大墙钟时间（本次 20 iters 的 NVTX range 约 2.6ms，即 ~130us/iter，而无 profiler 时实验 4 实测 ~37us/iter），因此 `gpu_busy_pct` 的绝对值偏小（2%~7%）；但 kernel 级别耗时和「kernel 之间存在大量空隙、GPU 等待 CPU」的结论可靠，并与实验 4 互相印证。

---

## 5. 实验 4：CPU 是否成为 GPU 的供给瓶颈

**结果**

| impl | shape | dtype | GPU kernel (us) | CPU enqueue (us) | eager wall (us/iter) | CUDA Graph (us/iter) | graph speedup | CPU-bound? |
|---|---|---|---|---|---|---|---|---|
| triton | 32x128 | fp32 | 7.17 | 37.16 | 36.80 | 4.52 | 8.14x | **是** |
| torch | 32x128 | fp32 | 7.17 | 8.67 | 8.93 | 4.93 | 1.81x | 是 |
| triton | 1x1024 | fp32 | 6.14 | 37.22 | 38.01 | 4.57 | 8.32x | **是** |
| torch | 1x1024 | fp32 | 9.22 | 8.95 | 16.18 | 10.12 | 1.60x | 否 |
| triton | 128x4096 | fp16 | 8.19 | 38.93 | 39.03 | 8.36 | 4.67x | **是** |
| torch | 128x4096 | fp16 | 10.24 | 8.97 | 17.08 | 13.57 | 1.26x | 否 |
| triton | 1024x1000 | fp32 | 9.22 | 26.78 | 28.24 | 12.58 | 2.24x | **是** |
| torch | 1024x1000 | fp32 | 11.26 | 6.84 | 20.59 | 14.50 | 1.42x | 否 |

**分析**
1. **结论：是。** 对所有被测 shape，Day 8 Triton 的 CPU 侧 enqueue 间隔（27~39us）远大于 GPU kernel 执行时间（6~9us），GPU 在两次 kernel 之间明显空闲，CPU 是供给瓶颈。
2. **开销拆分**：
   - driver launch 本身：`cuLaunchKernelEx` ~5.3us（Nsight 实验 3）；
   - Triton Python wrapper（参数封装、`torch.empty` 输出分配、缓存查找等）：约 30us；
   - 对比 `torch.softmax` 的 CPU enqueue 仅 ~7~9us，比 Triton wrapper 轻约 4 倍。
3. **CUDA Graph 证实瓶颈在 CPU**：将 1000 次 Triton 调用捕获为一个 graph 后回放，per-iter 时间从 ~37us 降到 **~4.5us**（8.1x 加速），已与 Nsight 测得 kernel 时长（32x128: 3.1us）+ 连续发射间隔持平。说明 GPU 执行能力原本就有余量，限制来自 CPU 供给节奏。
4. **PyTorch 小 shape 也会接近边界**：32x128 上 torch 的 CPU enqueue（8.7us）略大于 kernel（7.2us），同样出现 CPU-bound；大 shape 时则不是。
5. **工程启示**：对于 LLM decode 等「许多短 kernel」的工作负载，CPU launch/Python 开销是关键瓶颈，应利用 CUDA Graph、减少 Python wrapper 层、合并 kernel、`torch.compile` 或缓存输出 buffer 等手段降低 CPU 每步开销。对 Triton kernel 可以考虑复用输出张量、减少 Python 层调用次数（例如批量/融合）。

---

## 6. 知识点总结

- **Kernel Launch Overhead**：单次 launch 的固定开销约 5~10us（driver API ~4~5us + Python/框架层开销，Triton wrapper 实测 ~27~39us/call）。小 kernel 的性能主要由它决定。
- **Memory Coalescing**：行连续访问（stride=1）达到 ~1.9 TB/s；转置后列方向 stride 大（非合并）带宽跌至 ~0.46 TB/s（4x 差距）。写 kernel 时尽量让相邻线程访问相邻地址。
- **Compute Bound / Memory Bound**：Softmax 属于典型的 memory-bound（逐元素 exp + reduction，算术强度低）。大 shape 实测可达 ~2.0 TB/s 接近 A100 峰值；小 shape 受 launch 开销主导；M 过小时并行度不足，需要 split-N 等策略。
- **CUDA Stream**：计时时可用不同的 stream/event 控制依赖；CUDA Graph 捕获固定序列的 launch，把大量 CPU launch 压缩为一次 graph replay，适合降低 launch 开销。
- **Nsight Systems 时间线**：用 NVTX 标注阶段，观察 GPU 行上 kernel 块的长度与间隙、CPU 侧 API 调用条，即可识别「GPU 在等 CPU」的气泡；注意 profiler 自身带来的额外开销，绝对 CPU 吞吐要结合无 profiler 的实测。

## 7. 局限与改进建议

- **测量环境**：共享集群 GPU 被占满，所有延迟结果有竞争噪声，部分离群值（如 triton GPU event max 2.6ms）来自调度抢占。如需高精度结论，应在独占 GPU 上复测（`CUDA_VISIBLE_DEVICES` 隔离 + 多轮 median）。
- **N=1000 的 3x 带宽口径**：Day 8 的实现固定读 2 遍输入；若把两遍改为「读一遍缓存到 shared/寄存器」，可减少 1/3 流量（但大 N 难以全缓存）。可在后续实验中尝试把 BLOCK_SIZE 按行覆盖（N≤4096 时一次加载并寄存，减少一次 HBM 读），观察带宽提升。
- **M 小 N 大**的并行度问题：可尝试 split-N + 两阶段归约、或每 program 处理多行，提高 SM 占用率。
- **Triton launch 开销**：如果要在生产中使用 Triton 跑短 kernel，建议配合 CUDA Graph 或复用 buffer，避免每步 Python wrapper 的 ~30us 开销。
