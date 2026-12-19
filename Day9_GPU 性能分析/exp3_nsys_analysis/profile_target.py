#!/usr/bin/env python
"""实验 3 的被分析程序：在 NVTX range 内运行 Triton / PyTorch Softmax。

用 Nsight Systems 采集 CUDA kernel 时间线和 NVTX 标注：
  nsys profile --trace=cuda,nvtx,osrt -o out/softmax_profile python profile_target.py

每个 NVTX range 结束时 synchronize，避免不同实验段的 kernel 在时间线上重叠，
便于按段统计 GPU 时间。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import load_day8_softmax  # noqa: E402


def run_block(label: str, fn, iters: int) -> None:
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(label)
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    softmax_triton = load_day8_softmax()

    # 准备数据：一个大 shape（带宽主导）+ 一个中等 shape + 一个小 shape（launch 开销主导）
    cases = [
        ("fp32_1024x1000", (1024, 1000), torch.float32),
        ("fp16_128x4096", (128, 4096), torch.float16),
        ("fp32_32x128", (32, 128), torch.float32),
    ]
    tensors = {
        name: torch.randn(shape, device="cuda", dtype=dtype)
        for name, shape, dtype in cases
    }

    # Warmup：不放入 NVTX 标注（避免首次 JIT/编译/allocator 干扰）
    torch.cuda.nvtx.range_push("warmup")
    for name, _, _ in cases:
        x = tensors[name]
        softmax_triton(x)
        torch.softmax(x, dim=-1)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    for name, _, _ in cases:
        x = tensors[name]
        run_block(f"triton_{name}", lambda x=x: softmax_triton(x), args.iters)
        run_block(f"torch_{name}", lambda x=x: torch.softmax(x, dim=-1), args.iters)

    print(f"profiled {len(cases)} cases x 2 impls x {args.iters} iters")


if __name__ == "__main__":
    main()
