# 实验 2：测试不同 Tensor Shape

## 目的
遍历不同 `(M, N)` 形状与 dtype，观察 Triton Softmax 与 `torch.softmax` 的延迟、带宽、瓶颈类型变化；并额外对比连续输入与转置（非连续）输入，验证 Memory Coalescing 的影响。

## 文件
- `sweep_shapes.py`：shape 扫描 + 连续性对照。
- `out/shape_sweep.csv` / `.json` / `.md`：完整结果。
- `out/coalescing.csv`：连续性对照结果。

## 运行
```bash
cd "Day9_GPU 性能分析"
CUDA_VISIBLE_DEVICES=0 /home/niuxiang/miniconda3/envs/infraLearning/bin/python \
  exp2_tensor_shapes/sweep_shapes.py --warmup 3 --iters 20
```

## 瓶颈分类规则（启发式）
- `memory_bound`：实测时间达到理论显存时间（3x 逻辑流量 / 2039 GB/s）的 50% 以上。
- `low_parallelism`：未达显存带宽且 `M < 128`（Triton 每个 program 处理一行，program 数太少，SM 并行度不足）。
- `launch_bound`：其余情况，主要由 ~5-10 us 的 kernel launch 固定开销主导。

## 关键结果（节选，完整见 `out/shape_sweep.md`）

| dtype | M | N | triton_us | torch_us | torch/triton | triton_BW GB/s | bottleneck |
|---|---|---|---|---|---|---|---|
| fp32 | 1 | 128 | 7.2 | 7.2 | 1.00 | 0.2 | low_parallelism |
| fp32 | 1 | 151936 | 112.6 | 68.6 | 0.61 | 16.2 | low_parallelism |
| fp32 | 64 | 151936 | 164.9 | 134.1 | 0.81 | 707.8 | low_parallelism |
| fp32 | 128 | 4096 | 9.2 | 11.3 | 1.22 | 682.7 | launch_bound |
| fp32 | 512 | 8192 | 23.6 | 39.9 | 1.70 | 2137.0 | memory_bound |
| fp32 | 4096 | 4096 | 94.7 | 107.5 | 1.14 | 2125.5 | memory_bound |
| fp32 | 16384 | 256 | 28.7 | 24.6 | 0.86 | 1755.4 | memory_bound |
| fp16 | 512 | 8192 | 17.4 | 36.9 | 2.12 | 1445.6 | memory_bound |
| fp16 | 4096 | 4096 | 49.2 | 103.9 | 2.11 | 2048.0 | memory_bound |
| fp16 | 1024 | 32768 | 130.0 | 141.8 | 1.09 | 1548.1 | memory_bound |

### Memory Coalescing（shape=(2048, 4096), fp32）
| layout | stride | triton_ms | torch_ms | triton_BW GB/s |
|---|---|---|---|---|
| contiguous | (4096, 1) | 0.0532 | 0.0584 | 1890.5 |
| transposed_noncontig | (1, 2048) | 0.2181 | 0.1720 | 461.5 |

## 结论
1. **极小 / 中等 shape**：延迟都在 7~10 us 附近，被 kernel launch 固定开销主导；按有效带宽算利用率极低。
2. **大 shape**：进入 memory-bound 区，Triton 在 fp16 (4096,4096) 上达到 2.11x PyTorch；部分 shape 因数据可放入 L2（A100 40MB），表观带宽可超过 HBM 峰值 2039 GB/s。
3. **少行大列的 shape（M 小、N 大，如 (1, 151936)、(64, 151936)）**：Day 8 每行一个 program，只有 M 个 program，SM 吃不满；且 N > 4096 时行内两遍分块循环，Triton 反而慢于 PyTorch（0.61x~0.81x）。可改进方向：把一行拆给多个 program（split-N）+ 两阶段归约，或增大 BLOCK_SIZE/num_warps。
4. **Memory Coalescing**：转置（列方向 stride=2048）使访存无法合并，Triton 延迟从 53.2us 增至 218.1us（4.1x），带宽从 1890 GB/s 跌至 461 GB/s；PyTorch 也变慢但幅度较小（3x），因其对非连续输入的行 softmax 做了不同调度。
5. **列数非 2 的幂 (N=1000)**：mask 带来少量额外开销，但 (1024,1000) fp32 仍能跑到 ~1200 GB/s。
