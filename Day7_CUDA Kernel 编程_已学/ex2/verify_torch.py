"""Day 7 / 实验 2 附加：用 PyTorch 校验 CUDA Reduce Sum 的结果。

脚本会调用已编译好的 ./reduce_sum 程序，解析它输出的 GPU 结果，
再用 PyTorch 以完全相同的输入公式求和并比较。

用法（在 ex2 目录下）：
    python verify_torch.py
    python verify_torch.py 1000 1024 65536 1048576 16777216
"""

import re
import subprocess
import sys

import torch


def torch_reference(n: int):
    i = torch.arange(n, dtype=torch.int64)
    a = (i % 17).to(torch.float32) * 0.25 - 2.0
    ref_f32_cpu = a.sum()
    ref_f64_cpu = a.to(torch.float64).sum()
    ref_f32_gpu = a.cuda().sum().cpu() if torch.cuda.is_available() else None
    l1 = a.to(torch.float64).abs().sum().item()
    return ref_f32_cpu, ref_f64_cpu, ref_f32_gpu, l1


def run_cuda(binary: str, n: int, threads: int = 256):
    out = subprocess.run(
        [binary, str(n), str(threads)],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0 and "Sum:" not in out.stdout:
        raise RuntimeError(f"reduce_sum failed:\n{out.stdout}\n{out.stderr}")
    m = re.search(r"^Sum:\s*(\S+)", out.stdout, re.MULTILINE)
    if not m:
        raise RuntimeError(f"Cannot parse 'Sum:' line from:\n{out.stdout}")
    return float(m.group(1)), out.stdout


def main():
    binary = "./reduce_sum"
    ns = [int(x) for x in sys.argv[1:]] or [1000, 1024, 65536, 1048576, 16777216]

    all_ok = True
    for n in ns:
        gpu_sum, _ = run_cuda(binary, n)
        ref_f32, ref_f64, ref_f32_gpu, l1 = torch_reference(n)

        # 浮点加法顺序不同会带来舍入误差，用 L1 范数做相对误差尺度
        tol = 1e-4 * l1
        err_f64 = abs(gpu_sum - ref_f64.item())
        ok = err_f64 <= tol

        line = (f"N={n:<9d} CUDA={gpu_sum:<14.6f} "
                f"torch_cpu_f32={ref_f32.item():<14.6f} "
                f"torch_cpu_f64={ref_f64.item():<14.6f} "
                f"|err_f64|={err_f64:.3e} tol={tol:.3e}")
        if ref_f32_gpu is not None:
            err_gpu = abs(gpu_sum - ref_f32_gpu.item())
            line += f" |err_torch_cuda|={err_gpu:.3e}"
        line += f" -> {'PASSED' if ok else 'FAILED'}"
        print(line)
        all_ok = all_ok and ok

    print("Overall:", "PASSED" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
