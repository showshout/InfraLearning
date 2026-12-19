#!/usr/bin/env python
"""实验 1：对 Day 8 Triton Softmax 做 Benchmark。

对比：
  - Day 8 Triton softmax（online softmax，每行一个 program）
  - torch.softmax

指标：
  - 延迟（CUDA Event 逐次计时，median / min / mean）
  - 有效带宽（按 2 读 1 写 = 3x 逻辑流量计算）
  - 相对 PyTorch 的加速比 / 正确性误差
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import (  # noqa: E402
    A100_PEAK_BW_GBPS,
    bench_cuda_events,
    format_markdown_table,
    gbps,
    load_day8_softmax,
    logical_bytes,
    save_csv,
    save_json,
)

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=2, default=[1024, 1000], metavar=("M", "N"))
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    shape = tuple(args.shape)
    m, n = shape

    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)

    softmax_triton = load_day8_softmax()

    # 正确性校验
    y_ref = torch.softmax(x, dim=-1)
    y_tri = softmax_triton(x)
    max_err = (y_ref.float() - y_tri.float()).abs().max().item()
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=atol)

    results = {}
    for name, fn in [
        ("triton_day8", lambda: softmax_triton(x)),
        ("torch_softmax", lambda: torch.softmax(x, dim=-1)),
    ]:
        stats = bench_cuda_events(fn, warmup=args.warmup, iters=args.iters)
        stats["bw_3x_GBps"] = gbps(logical_bytes(shape, dtype, passes=3), stats["median_ms"])
        stats["bw_2x_GBps"] = gbps(logical_bytes(shape, dtype, passes=2), stats["median_ms"])
        stats["pct_peak_bw_3x"] = 100.0 * stats["bw_3x_GBps"] / A100_PEAK_BW_GBPS
        results[name] = stats

    speedup = results["torch_softmax"]["median_ms"] / results["triton_day8"]["median_ms"]

    rows = []
    for name, s in results.items():
        rows.append(
            {
                "impl": name,
                "median_ms": f"{s['median_ms']:.4f}",
                "min_ms": f"{s['min_ms']:.4f}",
                "mean_ms": f"{s['mean_ms']:.4f}",
                "std_ms": f"{s['std_ms']:.4f}",
                "bw_3x_GBps": f"{s['bw_3x_GBps']:.1f}",
                "bw_2x_GBps": f"{s['bw_2x_GBps']:.1f}",
                "pct_peak_3x": f"{s['pct_peak_bw_3x']:.1f}",
            }
        )

    print(f"shape={shape}, dtype={args.dtype}, max_error={max_err:.3e}")
    print(f"warmup={args.warmup}, iters={args.iters}")
    print(format_markdown_table(rows))
    print(f"torch / triton (median): {speedup:.2f}x")

    save_csv(OUT / "benchmark_results.csv", rows)
    save_json(
        OUT / "benchmark_results.json",
        {
            "shape": shape,
            "dtype": args.dtype,
            "max_error": max_err,
            "speedup_torch_over_triton": speedup,
            "results": results,
        },
    )
    print(f"results saved to {OUT}")


if __name__ == "__main__":
    main()
