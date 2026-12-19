# 实验 1：对 Day 8 Softmax 做 Benchmark

## 目的
使用 CUDA Event 对 Day 8 的 Triton Softmax 实现做基准测试，对比 `torch.softmax` 的延迟、有效显存带宽与相对性能。

## 文件
- `benchmark.py`：benchmark 主脚本（直接通过 importlib 加载 `Day8_Triton 入门/ex3.py` 中的 `softmax`）。
- `out/benchmark_results.csv` / `.json`：最近一次运行结果。

## 运行
```bash
cd "Day9_GPU 性能分析"
CUDA_VISIBLE_DEVICES=0 /home/niuxiang/miniconda3/envs/infraLearning/bin/python \
  exp1_softmax_benchmark/benchmark.py --shape 1024 1000 --dtype fp32 --warmup 10 --iters 50
```

## 测量方法
- 预热 `warmup` 次（触发 Triton JIT 编译与缓存）。
- 逐次记录 `torch.cuda.Event` 的 start/end，同步后统计 median / min / mean / std。
- 有效带宽按 **2 读 1 写**（Day 8 实现先 online 求 max/sum，再读一遍写回，共 3x 逻辑流量）计算；同时给出理想 2x 流量带宽与占 A100 峰值带宽（2039 GB/s）比例。

## 最近一次结果（A100-SXM4-80GB，fp32，shape=(1024, 1000)）
```
shape=(1024, 1000), dtype=fp32, max_error=7.451e-09
| impl | median_ms | min_ms | mean_ms | std_ms | bw_3x_GBps | bw_2x_GBps | pct_peak_3x |
| triton_day8 | 0.0102 | 0.0102 | 0.0107 | 0.0006 | 1200.0 | 800.0 | 58.9 |
| torch_softmax | 0.0123 | 0.0123 | 0.0127 | 0.0007 | 1000.0 | 666.7 | 49.0 |
torch / triton (median): 1.20x
```

## 分析
- 正确性：max error ~7.5e-9，满足 fp32 精度要求。
- 该 shape 下 Day 8 Triton 比 PyTorch 快约 **1.20x**，逻辑带宽 1200 GB/s（约 59% 理论峰值）。
- 数据总量约 8 MB（1024×1000×4B × 3），远小于 L2，部分命中 L2 时带宽可超过 HBM 峰值（见实验 2 中 (512,8192) 达到 ~2100 GB/s）。
- 注意：测试时集群所有 GPU 均处于 99%~100% 利用率（共享占用），计时存在竞争噪声；上述结果取 median 以减小干扰。
