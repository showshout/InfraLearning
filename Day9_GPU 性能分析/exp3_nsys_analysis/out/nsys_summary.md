# Nsight Systems 分析摘要

- 采集到的 GPU kernel 总数：129（warmup 与正式实验均包含）

## 1. 按 NVTX Range 统计


| range | h_range_us | kernel_count | kernel_us_total | kernel_us_avg | gpu_busy_pct | cpu_launch_median_us | cpu_launch_sum_us |
| --- | --- | --- | --- | --- | --- | --- | --- |
| warmup | 540126.03 | 9 | 67.58 | 7.51 | 0.0 | 22.95 | 20062.87 |
| triton_fp32_1024x1000 | 2646.17 | 20 | 142.08 | 7.1 | 5.4 | 4.67 | 100.72 |
| torch_fp32_1024x1000 | 2731.67 | 20 | 190.91 | 9.55 | 7.0 | 3.96 | 83.4 |
| triton_fp16_128x4096 | 2653.03 | 20 | 108.16 | 5.41 | 4.1 | 4.42 | 92.99 |
| torch_fp16_128x4096 | 2704.0 | 20 | 164.74 | 8.24 | 6.1 | 3.96 | 82.2 |
| triton_fp32_32x128 | 2603.29 | 20 | 61.73 | 3.09 | 2.4 | 4.51 | 97.8 |
| torch_fp32_32x128 | 2595.9 | 20 | 68.58 | 3.43 | 2.6 | 3.97 | 85.29 |


> `h_range_us`：NVTX range 的墙钟时长；`gpu_busy_pct`：range 内 kernel 累计时间 / range 时长。


## 2. 按 Kernel 名称汇总


| kernel | count | total_us | avg_us | median_us | min_us | max_us |
| --- | --- | --- | --- | --- | --- | --- |
| softmax_kernel | 63 | 330.72 | 5.25 | 5.38 | 3.01 | 9.25 |
| softmax_warp_forward | 42 | 275.17 | 6.55 | 6.75 | 3.36 | 11.84 |
| cunn_SoftMaxForwardReg | 21 | 173.06 | 8.24 | 8.19 | 8.16 | 8.77 |
| distribution_elementwise_grid_stride_kernel | 3 | 24.83 | 8.28 | 8.86 | 3.04 | 12.93 |


## 3. Launch API 开销（CPU 侧）


| api | count | median_us | p90_us | max_us |
| --- | --- | --- | --- | --- |
| cuLaunchKernelEx | 63 | 4.57 | 6.19 | 17.38 |
| cudaLaunchKernel_v7000 | 66 | 4.0 | 7.4 | 19964.47 |


> 注意：`cudaLaunchKernel` 的 max 包含首次调用时的库/模块懒加载（Warmup 中可达毫秒级），稳态开销看 `median_us`。CPU 侧 Python wrapper（参数处理、torch.empty 分配等）的开销不在这张表里，但会体现在 NVTX range 的墙钟时间与 `gpu_busy_pct` 上。
