"""Day 10 实验四：比较有无 KV Cache 的推理计算时间。

固定模型、Prompt 长度和生成长度，在相同输入下分别用
「无缓存重新计算完整序列」和「有缓存只计算新增 token」生成，
用 CUDA 同步 + 多次重复取中位数，比较耗时并计算加速比。

计时口径包含 Prefill、逐步生成、Python 调度和张量拼接开销，
用于观察趋势，不等同于线上 TTFT / TPOT。

运行：python ex4.py
"""

import statistics
import sys
import time
from pathlib import Path

import torch

# 复用 ex3 的模型与带/不带缓存的生成函数
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ex3"))
from ex3 import TinyLM, check_cache, generate  # noqa: E402


def benchmark(run, device, warmup=3, repeats=10):
    """预热后重复计时，返回中位数（毫秒）。"""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        run()
        sync()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device,
          "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    vocab, hidden, heads = 4096, 512, 8
    model = TinyLM(vocab, hidden, heads).eval().to(device)
    print(f"模型: vocab={vocab}, hidden={hidden}, heads={heads}, layers=1\n")

    # 先做正确性检查：有缓存与无缓存生成的 logits / token 必须一致
    check_cache(model, torch.randint(vocab, (1, 12), device=device))

    if device.type == "cuda":
        lengths, steps = [32, 128, 256, 512, 1024], 32
    else:
        lengths, steps = [32, 128], 8

    print(f"{'prompt_len':>10} {'steps':>6} {'no_cache_ms':>12} "
          f"{'cache_ms':>10} {'speedup':>8}")
    for n in lengths:
        prompt = torch.randint(vocab, (1, n), device=device)
        plain = benchmark(lambda: generate(model, prompt, steps, use_cache=False,
                                           verbose=False), device)
        cached = benchmark(lambda: generate(model, prompt, steps, use_cache=True,
                                            verbose=False), device)
        print(f"{n:>10} {steps:>6} {plain:>12.3f} {cached:>10.3f} "
              f"{plain / cached:>8.2f}x")

    print("\n说明：")
    print("- speedup = no_cache_ms / cache_ms；小 Prompt / 短生成时 Python 调度和")
    print("  拼接开销占比更高，加速比可能低于长序列；")
    print("- 无缓存时每步处理长度线性增长，总计算量约为 O(steps * prompt_len^2)；")
    print("  有缓存时 Prefill 只做一次，Decode 每步只处理 1 个 token，")
    print("  核心 Attention 计算量从每步 O(S^2 D) 降为 O(S D)。")


if __name__ == "__main__":
    main()
