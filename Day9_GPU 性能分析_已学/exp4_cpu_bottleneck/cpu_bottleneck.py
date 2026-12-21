#!/usr/bin/env python
"""实验 4：观察 CPU 是否成为 GPU 的供给瓶颈。

思路：GPU 执行一个 kernel 需要 CPU 先完成 Python 调用、参数处理、launch API 和
显存分配（torch.empty）等主机侧工作。若「CPU 每次 launch 的间隔」>「GPU 执行一个
kernel 的时间」，GPU 在两次 kernel 之间就会出现空闲气泡，CPU 成为供给瓶颈。

本脚本对同一 Softmax：
  1. 测量 CPU 侧连续 launch 的 enqueue 间隔（perf_counter，不 sync）。
  2. 测量单次 kernel 的纯 GPU 执行时间（CUDA Event）。
  3. 测量 N 次连续调用的总墙钟时间 / 每次迭代（包含可能的 CPU 瓶颈）。
  4. 用 CUDA Graph 捕获同样的 N 次 Triton kernel 后回放：CPU 只需一次 graph launch，
     若回放后每次迭代时间显著下降并接近 GPU 执行时间，即证明原先受 CPU 供给限制。
  5. 对比 Triton Python wrapper 与 torch.softmax 的 CPU 侧开销。
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import (  # noqa: E402
    bench_cuda_events,
    format_markdown_table,
    load_day8_softmax,
    save_csv,
    save_json,
)

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def measure_enqueue_interval_us(fn, n: int) -> float:
    """连续调用 n 次（不 sync），返回 CPU 侧每次调用的墙钟间隔（us）。

    若 GPU 远快于 CPU，总时间完全由 CPU enqueue 决定；若 GPU 更慢，队列被填满后
    CPU 会被反压阻塞，此时该值 ≈ GPU 吞吐间隔（上限）。
    """
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def measure_wall_per_iter_us(fn, n: int) -> float:
    """n 次连续调用的平均墙钟时间（含末尾 sync），单位 us。"""
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def measure_cuda_graph(fn, n: int, iters: int = 50) -> dict:
    """把 n 次 fn() 捕获为一个 CUDA Graph 并回放计时。"""
    # warmup，触发 Triton JIT / allocator 初始化（捕获前必须完成）
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n):
            fn()

    # 回放计时（CUDA Event）
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    replay_ms = statistics.median(
        a.elapsed_time(b) for a, b in zip(starts, ends)
    )
    # CPU 侧 graph.replay 调用开销
    t0 = time.perf_counter()
    for _ in range(50):
        graph.replay()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    cpu_launch_us = (t1 - t0) / 50 * 1e6
    return {
        "graph_total_ms": replay_ms,
        "graph_per_iter_us": replay_ms * 1e3 / n,
        "graph_cpu_launch_us": cpu_launch_us,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=1000)
    args = parser.parse_args()

    softmax_triton = load_day8_softmax()

    # 小 shape：GPU kernel 极短，最能暴露 CPU launch 开销
    cases = [
        ("triton", (32, 128), torch.float32),
        ("torch", (32, 128), torch.float32),
        ("triton", (1, 1024), torch.float32),
        ("torch", (1, 1024), torch.float32),
        ("triton", (128, 4096), torch.float16),
        ("torch", (128, 4096), torch.float16),
        ("triton", (1024, 1000), torch.float32),
        ("torch", (1024, 1000), torch.float32),
    ]

    rows: list[dict] = []
    details: list[dict] = []

    cache: dict[tuple, torch.Tensor] = {}

    for impl, shape, dtype in cases:
        if (shape, dtype) not in cache:
            cache[(shape, dtype)] = torch.randn(shape, device="cuda", dtype=dtype)
        x = cache[(shape, dtype)]

        if impl == "triton":
            fn = lambda x=x: softmax_triton(x)  # noqa: E731
        else:
            fn = lambda x=x: torch.softmax(x, dim=-1)  # noqa: E731

        gpu = bench_cuda_events(fn, warmup=20, iters=50)
        gpu_median_us = gpu["median_ms"] * 1e3

        # 先测短序列的 enqueue（保证队列不溢出，反映纯 CPU 供给能力）
        n_cpu = min(args.iters, 200)
        cpu_enqueue_us = measure_enqueue_interval_us(fn, n_cpu)
        wall_us = measure_wall_per_iter_us(fn, args.iters)

        graph = measure_cuda_graph(fn, args.iters)

        cpu_bound = cpu_enqueue_us > gpu_median_us * 1.1
        row = {
            "impl": impl,
            "shape": f"{shape[0]}x{shape[1]}",
            "dtype": str(dtype).replace("torch.", ""),
            "gpu_kernel_median_us": round(gpu_median_us, 2),
            "cpu_enqueue_us": round(cpu_enqueue_us, 2),
            "wall_per_iter_us": round(wall_us, 2),
            "graph_per_iter_us": round(graph["graph_per_iter_us"], 2),
            "graph_speedup": round(wall_us / graph["graph_per_iter_us"], 2),
            "cpu_bound": cpu_bound,
        }
        rows.append(row)
        details.append(
            {
                **row,
                "gpu_min_us": round(gpu["min_ms"] * 1e3, 2),
                "gpu_max_us": round(gpu["max_ms"] * 1e3, 2),
                "graph_total_ms": round(graph["graph_total_ms"], 3),
                "graph_cpu_launch_us": round(graph["graph_cpu_launch_us"], 2),
            }
        )

        print(
            f"{impl:<6} {row['shape']:<10} {row['dtype']:<8} | "
            f"GPU={gpu_median_us:>8.2f}us  CPU_enqueue={cpu_enqueue_us:>7.2f}us  "
            f"eager_wall={wall_us:>7.2f}us  graph={row['graph_per_iter_us']:>7.2f}us  "
            f"graph_speedup={row['graph_speedup']:>5.2f}x  "
            f"{'CPU-BOUND' if cpu_bound else 'GPU/fine'}",
            flush=True,
        )

    print()
    print(format_markdown_table(rows))

    save_csv(OUT / "cpu_bottleneck.csv", details)

    # 结论统计
    triton_small = rows[0]
    torch_small = rows[1]
    summary = {
        "rows": details,
        "observations": {
            "triton_small_cpu_bound": triton_small["cpu_bound"],
            "triton_small_gpu_us": triton_small["gpu_kernel_median_us"],
            "triton_small_cpu_enqueue_us": triton_small["cpu_enqueue_us"],
            "triton_small_graph_speedup": triton_small["graph_speedup"],
            "torch_small_gpu_us": torch_small["gpu_kernel_median_us"],
            "torch_small_cpu_enqueue_us": torch_small["cpu_enqueue_us"],
            "torch_small_graph_speedup": torch_small["graph_speedup"],
            "large_triton_gpu_us": rows[-2]["gpu_kernel_median_us"],
            "large_triton_wall_us": rows[-2]["wall_per_iter_us"],
        },
    }
    save_json(OUT / "cpu_bottleneck.json", summary)
    print(f"results saved to {OUT}")


if __name__ == "__main__":
    main()
