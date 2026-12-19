# 实验 4：观察 CPU 是否成为 GPU 的供给瓶颈

## 目的
测量 CPU 侧每次 launch 的供给间隔与 GPU 单次 kernel 执行时间，验证在短 kernel 场景下 CPU（Python wrapper + 参数处理 + 显存分配 + launch API）是否成为 GPU 的瓶颈；并用 CUDA Graph 回放作为对照实验证明瓶颈来自 CPU 供给。

## 文件
- `cpu_bottleneck.py`：主脚本。
- `out/cpu_bottleneck.csv` / `.json`：测量结果。

## 运行
```bash
cd "Day9_GPU 性能分析"
CUDA_VISIBLE_DEVICES=0 /home/niuxiang/miniconda3/envs/infraLearning/bin/python \
  exp4_cpu_bottleneck/cpu_bottleneck.py --iters 1000
```

## 测量方法
1. **GPU 单 kernel 时长**：CUDA Event 逐次计时取 median。
2. **CPU enqueue 间隔**：预热后连续调用 200 次、不 sync，用 `perf_counter` 测每次调用的墙钟间隔。若 GPU 比 CPU 快，队列不会满，结果直接反映 CPU 供给能力。
3. **eager wall time/iter**：连续调用 `--iters 1000` 次（末尾 sync）的平均墙钟时间。
4. **CUDA Graph 对照**：把同样的 1000 次调用捕获为一个 CUDA Graph 再回放，测每次回放的平均 GPU 时间。CPU 只需一次 graph launch；若 per-iter 时间大幅下降，说明之前的限制来自 CPU 供数而非 GPU 计算。
5. 对比 Triton `softmax(x)` 与 `torch.softmax(x, dim=-1)`。

## 最近一次结果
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

## 分析
1. **Triton 被 CPU 供给卡住**：所有测试 shape 下 GPU kernel 仅 6~9us，而 Triton 每次调用的 CPU enqueue 间隔高达 **27~39us**（约为 GPU 执行时间的 1~4 倍）。eager 模式下 GPU 大部分时间在等 CPU 发下一个 kernel，`gpu_busy_pct` 因此很低（与实验 3 一致）。
2. **瓶颈位置的进一步拆分**：
   - 纯 launch API（实验 3）：`cuLaunchKernelEx` ~5.3us；
   - Triton Python wrapper（tensor 参数检查/封装、输出 `torch.empty` 分配、cache 查找等）占了剩余 ~30us；
   - 对比 PyTorch `torch.softmax` 的 CPU enqueue 只有 ~7~9us（约 4 倍更轻），说明 Triton 的瓶颈主要在 Python 侧 wrapper 而不是 driver launch。
3. **CUDA Graph 证明**：把 1000 次 Triton launch 捕获成图后，每次迭代时间从 ~37us 降至 **~4.5us**（8.1x 加速），已经与 kernel 实际执行时间（Nsight 测得 3.1us）和 GPU 连续发射间隔相当。这直接证明原来的瓶颈是 CPU 供给，而非 GPU 算力/带宽。
4. **何时 CPU 不再是瓶颈**：当 GPU 单个 kernel 足够长（例如更大 shape 的毫秒级 kernel）或一次 launch 处理更多数据时，CPU 间隔可被完全隐藏在 GPU 执行中；但在 LLM 解码这类「很多极小 kernel」的场景，CPU launch 开销会成为决定性瓶颈，需要用 CUDA Graph / `torch.compile` / 合 kernel / 减少 Python 层包装来缓解。
5. **噪声说明**：共享集群 GPU 负载很高，CUDA Event 偶发极大离群值（如 triton 32x128 的 max ~2.6ms、Triton eager 偶尔抖动）；表中均取 median，趋势稳定可复现。
