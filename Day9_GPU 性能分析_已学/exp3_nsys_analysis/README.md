# 实验 3：用 Nsight Systems 分析执行时间

## 目的
用 Nsight Systems 采集 Triton / PyTorch Softmax 的 CUDA kernel 时间线与 NVTX 标注，观察 kernel 时长、kernel 名称、launch API 开销以及 GPU 时间线中的空隙。

## 文件
- `profile_target.py`：被分析程序；用 NVTX range 分别标注 3 个 shape × (Triton, PyTorch)，每组 20 次迭代并 sync。
- `run_nsys.sh`：一键完成 `nsys profile` → `nsys export --type sqlite` → `nsys stats` → 自定义摘要。
- `summarize_nsys.py`：解析 sqlite，按 NVTX range 统计 kernel 数/总时长/avg/GPU busy 占比与 launch API 开销。
- `out/softmax_profile.nsys-rep`：Nsight Systems 时间线文件（可用 `nsys-ui` 打开）。
- `out/softmax_profile.sqlite`、`out/stats_*.csv`、`out/nsys_summary.md`：导出与摘要结果。

## 运行
```bash
cd "Day9_GPU 性能分析"
CUDA_VISIBLE_DEVICES=0 bash exp3_nsys_analysis/run_nsys.sh
# 可调 ITERS: ITERS=20 bash exp3_nsys_analysis/run_nsys.sh
```
脚本优先使用 `NSYS_BIN` 环境变量；默认使用 `infraLearning` 环境内自带的
`nsight-compute-2025.1.0/host/target-linux-x64/nsys`（Nsight Systems 2025.1.0）。

需要查看图形化时间线时：
```bash
nsys-ui "Day9_GPU 性能分析/exp3_nsys_analysis/out/softmax_profile.nsys-rep"
```

## 最近一次结果要点（`out/nsys_summary.md`）

### 按 Kernel 名称
| kernel | count | avg_us | median_us | 说明 |
|---|---|---|---|---|
| `softmax_kernel` | 63 | 5.29 | 5.31 | Day 8 Triton kernel（其中 3 次在 warmup 段） |
| `softmax_warp_forward` | 42 | 6.64 | 6.85 | PyTorch 小/中型 shape softmax |
| `cunn_SoftMaxForwardReg` | 21 | 8.22 | 8.16 | PyTorch 大列(1024x1000 fp32) softmax |
| `distribution_elementwise_grid_stride_kernel` | 3 | 8.74 | 9.34 | torch.randn 生成输入（不在 NVTX 正式段内） |

### 按 NVTX Range（20 iters / range）
| range | kernel_us_avg | gpu_busy_pct | cpu_launch_median_us |
|---|---|---|---|
| triton_fp32_1024x1000 | 7.35 | 5.5% | 4.81 |
| torch_fp32_1024x1000 | 9.84 | 7.0% | 3.77 |
| triton_fp16_128x4096 | 5.49 | 4.2% | 4.74 |
| torch_fp16_128x4096 | 8.44 | 6.0% | 3.80 |
| triton_fp32_32x128 | 3.14 | 2.4% | 4.63 |
| torch_fp32_32x128 | 3.68 | 2.8% | 3.80 |

### Launch API 稳态开销
| api | count | median_us | p90_us |
|---|---|---|---|
| `cuLaunchKernelEx`（Triton） | 63 | 5.29 | 7.28 |
| `cudaLaunchKernel_v7000`（PyTorch） | 66 | 4.27 | 7.88 |

## 分析
1. **Kernel 粒度**：所有正式实验的 softmax kernel 都只有 3~10us，属于极短 kernel；GPU 侧执行时间远小于 CPU 侧每次调用的供给间隔（Python wrapper + launch，见实验 4 约 37us/call），因此时间线上 kernel 之间存在明显空隙，`gpu_busy_pct` 仅个位数百分比。
2. **Triton vs PyTorch kernel**：同一 shape 下 Triton `softmax_kernel` 平均 7.35us，PyTorch 为 9.84us（1024x1000 fp32）；fp16 128x4096 为 5.49us vs 8.44us，与实验 1/2 的 event 计时趋势一致。
3. **Launch API**：Triton 走 driver API `cuLaunchKernelEx`，单次纯 API 调用约 5.3us；PyTorch 走 runtime API `cudaLaunchKernel`，约 4.3us。两者都只是 CPU 侧总开销的一部分（Triton Python wrapper 还有 ~30us 额外开销，见实验 4）。
4. **首次调用开销**：`cudaLaunchKernel` 的 max 达到 ~19ms，来自 warmup 中首次加载 CUDA 模块/库的懒加载，属于一次性开销，稳态应看 median。
5. **Nsight Systems 开销提示**：启用 CUPTI 采集后，NVTX range 的墙钟时间被显著放大（本次集群共享、CPU 竞争严重时单 range 约 2.6ms，20 iters，折合 ~130us/iter；无 profiler 时实测约 37us/iter）。因此：
   - kernel 自身时长、kernel 名称、launch API 调用耗时是可信的；
   - 绝对 CPU 侧吞吐应以实验 4 的无 profiler 计时为准；
   - `gpu_busy_pct` 的绝对值受采集放大影响，但「GPU 大量空闲」的趋势与实验 4 相互印证。
6. **时间线读法**：在 `nsys-ui` 中可以看到 CPU 线程的 NVTX 彩色区间、CUDA API 调用条和 GPU 行上的短 kernel 块；kernel 块之间的空白就是等待 CPU 下一次 launch 的时间（CPU-bound 气泡）。
