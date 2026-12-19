#!/usr/bin/env python
"""实验 2：测试不同 Tensor Shape（含 dtype 与内存连续性）。

对每个 shape 对比 Day 8 Triton softmax 与 torch.softmax：
  - 延迟、有效带宽、相对 PyTorch 性能
  - 与理论显存时间（3x 流量 / A100 峰值带宽）对比
  - 按规模给出瓶颈分类：
      * launch_bound   : 总时间 < 20us，kernel launch 开销占主导
      * low_parallelism: M（program 数）< 128，SM 并行度不足
      * memory_bound   : 大 shape，显存带宽主导
  - 额外测试非连续（转置）输入，观察 Memory Coalescing 的影响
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

# (M, N)：覆盖极小/非 2 次幂/大列/低行数/大矩阵等典型形态
SHAPES = [
    (1, 128),
    (1, 4096),
    (1, 65536),
    (1, 151936),
    (16, 1024),
    (64, 151936),
    (128, 1024),
    (128, 4096),
    (512, 8192),
    (1024, 1000),
    (1024, 32768),
    (4096, 1024),
    (4096, 4096),
    (8192, 512),
    (16384, 256),
]


def classify(shape: tuple[int, int], triton_median_ms: float, theoretical_us: float) -> str:
    """基于实测时间与显存理论时间的比例粗略判断瓶颈类型。"""
    m, _ = shape
    actual_us = triton_median_ms * 1e3
    # 实测达到理论显存时间的 50% 以上：显存带宽主导
    if theoretical_us >= 0.5 * actual_us:
        return "memory_bound"
    # 行数（program 数）太少：GPU 并行度不足，无法吃满带宽
    if m < 128:
        return "low_parallelism"
    # 其余主要被 kernel launch 固定开销（~5-10us）主导
    return "launch_bound"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--dtypes", nargs="+", default=["fp32", "fp16"])
    args = parser.parse_args()

    softmax_triton = load_day8_softmax()
    rows: list[dict] = []

    for dtype_name in args.dtypes:
        dtype = {"fp32": torch.float32, "fp16": torch.float16}[dtype_name]
        for shape in SHAPES:
            m, n = shape
            numel = m * n
            # 大 tensor 少跑几次，节省时间
            iters = args.iters if numel <= 16_000_000 else max(10, args.iters // 3)

            x = torch.randn(shape, device="cuda", dtype=dtype)
            y_ref = torch.softmax(x, dim=-1)
            y_tri = softmax_triton(x)
            max_err = (y_ref.float() - y_tri.float()).abs().max().item()
            atol = 1e-5 if dtype == torch.float32 else 1e-2
            torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=atol)

            tri = bench_cuda_events(lambda: softmax_triton(x), warmup=args.warmup, iters=iters)
            ref = bench_cuda_events(lambda: torch.softmax(x, dim=-1), warmup=args.warmup, iters=iters)

            nbytes3 = logical_bytes(shape, dtype, passes=3)
            tri_bw = gbps(nbytes3, tri["median_ms"])
            ref_bw = gbps(nbytes3, ref["median_ms"])
            theoretical_us = nbytes3 / (A100_PEAK_BW_GBPS * 1e9) * 1e6

            rows.append(
                {
                    "dtype": dtype_name,
                    "M": m,
                    "N": n,
                    "numel": numel,
                    "triton_median_ms": round(tri["median_ms"], 4),
                    "torch_median_ms": round(ref["median_ms"], 4),
                    "torch_over_triton": round(ref["median_ms"] / tri["median_ms"], 2),
                    "triton_BW_GBps": round(tri_bw, 1),
                    "torch_BW_GBps": round(ref_bw, 1),
                    "theoretical_mem_us": round(theoretical_us, 2),
                    "max_err": f"{max_err:.2e}",
                    "bottleneck": classify(shape, tri["median_ms"], theoretical_us),
                }
            )
            print(
                f"[{dtype_name}] M={m:>5}, N={n:>6} | "
                f"triton={tri['median_ms']*1e3:>9.2f}us torch={ref['median_ms']*1e3:>9.2f}us "
                f"speedup={ref['median_ms']/tri['median_ms']:>5.2f}x "
                f"BW={tri_bw:>7.1f}GB/s ({rows[-1]['bottleneck']})",
                flush=True,
            )
            del x, y_ref, y_tri

    # ---- Memory Coalescing 对照：连续 vs 转置(非连续) ----
    coalescing_rows: list[dict] = []
    # 转置输入 shape=(2048, 4096)：x_t = base.t()，base 为 (4096, 2048) 连续
    # 逻辑上按行 softmax，但列方向 stride=2048（非连续），触发非合并访存。
    base = torch.randn(4096, 2048, device="cuda", dtype=torch.float32)
    contig = base.t().contiguous()  # (2048, 4096) 连续
    transposed = base.t()  # (2048, 4096)，stride=(1, 2048)
    assert transposed.shape == contig.shape
    torch.testing.assert_close(
        softmax_triton(contig), torch.softmax(contig, dim=-1), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        softmax_triton(transposed), torch.softmax(transposed, dim=-1), atol=1e-5, rtol=1e-5
    )
    for label, x, stride in [
        ("contiguous", contig, contig.stride()),
        ("transposed_noncontig", transposed, transposed.stride()),
    ]:
        tri = bench_cuda_events(lambda: softmax_triton(x), warmup=5, iters=20)
        ref = bench_cuda_events(lambda: torch.softmax(x, dim=-1), warmup=5, iters=20)
        nbytes3 = logical_bytes(tuple(x.shape), torch.float32, passes=3)
        row = {
            "layout": label,
            "shape": str(tuple(x.shape)),
            "stride": str(stride),
            "triton_median_ms": round(tri["median_ms"], 4),
            "torch_median_ms": round(ref["median_ms"], 4),
            "triton_BW_GBps": round(gbps(nbytes3, tri["median_ms"]), 1),
            "torch_BW_GBps": round(gbps(nbytes3, ref["median_ms"]), 1),
        }
        coalescing_rows.append(row)
        print(
            f"[coalescing] {label:<22} stride={stride} | "
            f"triton={tri['median_ms']*1e3:>9.2f}us torch={ref['median_ms']*1e3:>9.2f}us",
            flush=True,
        )

    save_csv(OUT / "shape_sweep.csv", rows)
    save_csv(OUT / "coalescing.csv", coalescing_rows)
    save_json(OUT / "shape_sweep.json", {"shapes": rows, "coalescing": coalescing_rows})
    (OUT / "shape_sweep.md").write_text(
        format_markdown_table(rows) + "\n### Memory Coalescing\n\n" + format_markdown_table(coalescing_rows),
        encoding="utf-8",
    )
    print(f"results saved to {OUT}")


if __name__ == "__main__":
    main()
