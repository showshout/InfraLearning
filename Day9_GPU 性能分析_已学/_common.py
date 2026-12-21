"""Day 9 性能分析实验公共工具。

- 直接加载 Day 8 的 Triton Softmax 实现，保证 benchmark 对象就是 Day 8 的代码。
- 提供基于 CUDA Event 的计时、带宽换算、结果保存工具。
"""

from __future__ import annotations

import csv
import importlib.util
import json
import pathlib
import statistics
from typing import Callable, Iterable

import torch

DAY9_DIR = pathlib.Path(__file__).resolve().parent
DAY8_EX3 = DAY9_DIR.parent / "Day8_Triton 入门" / "ex3.py"

# A100-SXM4-80GB 理论峰值显存带宽 (GB/s)
A100_PEAK_BW_GBPS = 2039.0


def load_day8_softmax():
    """加载 Day 8 ex3.py 中的 softmax(x) 函数。"""
    spec = importlib.util.spec_from_file_location("day8_softmax_ex3", DAY8_EX3)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.softmax


def bench_cuda_events(
    fn: Callable[[], object],
    warmup: int = 10,
    iters: int = 50,
) -> dict:
    """用 CUDA Event 对 fn 做逐次计时。

    逐次记录 start/end event，同步后收集每个 iter 的 elapsed_time。
    返回 median / mean / min / max（单位 ms）。
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return {
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "std_ms": statistics.pstdev(times_ms) if len(times_ms) > 1 else 0.0,
    }


def logical_bytes(shape: tuple[int, int], dtype: torch.dtype, passes: int = 3) -> int:
    """计算逻辑显存流量（字节）。

    Softmax 至少需要读输入一遍、写输出一遍（passes=2）；
    Day 8 的实现分两遍读输入（online max/sum + 写回），共 2 读 1 写（passes=3）。
    """
    m, n = shape
    elem = torch.tensor([], dtype=dtype).element_size()
    return m * n * elem * passes


def gbps(nbytes: int, ms: float) -> float:
    if ms <= 0:
        return 0.0
    return nbytes / (ms * 1e-3) / 1e9


def save_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def format_markdown_table(rows: list[dict], headers: Iterable[str] | None = None) -> str:
    if not rows:
        return ""
    headers = list(headers or rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    return "\n".join(lines) + "\n"
