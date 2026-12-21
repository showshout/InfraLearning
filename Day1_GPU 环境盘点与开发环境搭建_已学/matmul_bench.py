"""task.md 第 3 项：GPU 矩阵乘法测试程序（正确性校验 + 性能基准）。

用法:
    conda run -n infraLearning python matmul_bench.py

说明:
- import check_cuda 是为了复用其中的 CUDA 设备可见性处理，并在导入 torch 前生效。
- 测的是 n x n 方阵乘法，计算量 = 2*n^3 FLOP，吞吐 = FLOP / 耗时。
"""

import time

import check_cuda  # noqa: F401  （先设置 CUDA_VISIBLE_DEVICES，再导入 torch）
import torch


def make_inputs(n, dtype, device):
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    return a, b


def benchmark_matmul(n, dtype, device, warmup=5, iters=20):
    """返回 (平均单次耗时秒数, TFLOPS)。"""
    a, b = make_inputs(n, dtype, device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    for _ in range(warmup):  # 预热：排除首次 CUDA 上下文/内核加载的开销
        torch.mm(a, b)
    sync()

    start = time.perf_counter()
    for _ in range(iters):
        torch.mm(a, b)
    sync()
    elapsed = (time.perf_counter() - start) / iters

    tflops = 2 * n**3 / elapsed / 1e12
    del a, b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return elapsed, tflops


def verify_correctness(device) -> bool:
    """用同一组输入对比 CPU 与 GPU 结果，确认 GPU 计算确实正确。"""
    torch.manual_seed(0)
    n = 512
    x = torch.randn(n, n)
    y = torch.randn(n, n)
    cpu_out = x @ y
    gpu_out = (x.to(device) @ y.to(device)).cpu()
    return torch.allclose(cpu_out, gpu_out, atol=1e-3, rtol=1e-3)


def print_header():
    print(f"{'配置':<28} {'单次耗时':>12} {'吞吐':>14}")
    print("-" * 58)


def main() -> None:
    gpu_ok = torch.cuda.is_available()
    if not gpu_ok:
        print("CUDA 不可用，无法进行 GPU 矩阵乘法测试。")
        return

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(0)
    print(f"GPU:                {props.name} (CC {props.major}.{props.minor}, {props.multi_processor_count} SM)")
    print(f"FP32 TF32 加速:      {'开启' if torch.backends.cuda.matmul.allow_tf32 else '关闭（默认）'}")

    if verify_correctness(device):
        print("正确性校验:         通过（GPU 与 CPU 结果一致）")
    else:
        print("正确性校验:         失败！GPU 结果与 CPU 不一致")

    sizes = (1024, 2048, 4096, 8192)

    print("\n=== GPU 矩阵乘法 ===")
    print_header()
    for dtype in (torch.float32, torch.float16):
        print(f"[{str(dtype).replace('torch.', '')}]")
        for n in sizes:
            elapsed, tflops = benchmark_matmul(n, dtype, device)
            print(f"{f'  {n}x{n} 方阵':<28} {elapsed * 1e3:>9.2f} ms {tflops:>10.2f} TFLOPS")

    print("\n=== CPU 矩阵乘法（对照） ===")
    print(f"CPU: {torch.get_num_threads()} 线程")
    print_header()
    for n in (512, 1024, 2048):
        elapsed, tflops = benchmark_matmul(n, torch.float32, torch.device("cpu"), warmup=2, iters=5)
        print(f"{f'  {n}x{n} 方阵':<28} {elapsed * 1e3:>9.2f} ms {tflops:>10.2f} TFLOPS")


if __name__ == "__main__":
    main()
