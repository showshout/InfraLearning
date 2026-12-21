"""Day 7 / 实验 1 附加：用 PyTorch 校验 CUDA Vector Add 的输出。

用法：
    1) 先运行 CUDA 程序并导出结果：
         ./vector_add 1048576 256 --dump c.bin
    2) 再运行本脚本：
         python verify_torch.py c.bin 1048576
"""

import sys

import numpy as np
import torch


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <c_dump.bin> <N>")
        sys.exit(2)

    dump_path = sys.argv[1]
    n = int(sys.argv[2])

    # CUDA 程序写出的原始 float32 二进制文件
    c_cuda = torch.from_numpy(np.fromfile(dump_path, dtype=np.float32))
    assert c_cuda.numel() == n, f"Expected {n} floats, got {c_cuda.numel()}"

    # 与 vector_add.cu 中 init_inputs() 完全相同的输入构造公式
    i = torch.arange(n, dtype=torch.int64)
    a = (i % 17).to(torch.float32) * 0.25 - 2.0
    b = (i % 13).to(torch.float32) * 0.5 + 1.0

    c_ref_cpu = torch.add(a, b)

    same_cpu = torch.allclose(c_cuda, c_ref_cpu, atol=1e-5, rtol=0.0)
    max_err_cpu = (c_cuda - c_ref_cpu).abs().max().item()
    print(f"PyTorch CPU add  : {'PASSED' if same_cpu else 'FAILED'} "
          f"(max abs err = {max_err_cpu:.3e})")

    ok = same_cpu
    if torch.cuda.is_available():
        c_ref_gpu = torch.add(a.cuda(), b.cuda()).cpu()
        same_gpu = torch.allclose(c_cuda, c_ref_gpu, atol=1e-5, rtol=0.0)
        max_err_gpu = (c_cuda - c_ref_gpu).abs().max().item()
        print(f"PyTorch CUDA add : {'PASSED' if same_gpu else 'FAILED'} "
              f"(max abs err = {max_err_gpu:.3e})")
        ok = ok and same_gpu
    else:
        print("PyTorch CUDA add : SKIPPED (CUDA not available)")

    print("Overall:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
