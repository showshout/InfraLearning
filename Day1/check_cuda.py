"""使用 PyTorch 检查 CUDA 是否可用，并打印 GPU 基本信息。

用法:
    conda run -n infraLearning python check_cuda.py

背景: 在容器里，nvidia-smi（走 NVML）能看到的 GPU 不一定都能被
CUDA 运行时访问（例如 cgroup 对 /dev/nvidiaN 有限制）。此时 PyTorch
的 device_count() 会多报一个，导致惰性初始化直接崩溃。脚本在 import
torch 之前先用 CUDA Driver API 探测真正可访问的设备数，并据此设置
CUDA_VISIBLE_DEVICES。
"""

import ctypes
import os


def probe_accessible_cuda_devices():
    """用 CUDA Driver API 查询当前进程真正能访问的 GPU 数量。"""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        if cuda.cuInit(0) != 0:
            return None
        count = ctypes.c_int()
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return None
        return count.value
    except OSError:  # 没有 CUDA 驱动
        return None


def limit_visible_devices_to_accessible() -> None:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return  # 用户已显式指定，尊重其设置
    count = probe_accessible_cuda_devices()
    if count is None:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(count))


limit_visible_devices_to_accessible()

import torch  # noqa: E402  （必须放在调整环境变量之后）


def short_error(exc: Exception) -> str:
    """提取异常的第一行有用信息，避免打印整段 traceback。"""
    return str(exc).strip().split("\n")[0]


def main() -> None:
    print(f"PyTorch 版本:        {torch.__version__}")
    print(f"PyTorch 编译 CUDA:   {torch.version.cuda or '无（CPU-only 版本）'}")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA 可用:           {'是' if cuda_ok else '否'}")
    if not cuda_ok:
        print("请检查 NVIDIA 驱动、CUDA Toolkit 与 PyTorch 版本的匹配关系。")
        return

    print(f"cuDNN 版本:          {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else '不可用'}")

    reported = torch.cuda.device_count()
    print(f"可见 GPU 数量:       {reported}")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    usable = []
    for i in range(reported):
        try:
            props = torch.cuda.get_device_properties(i)
            free_mem, total_mem = torch.cuda.mem_get_info(i)
        except Exception as exc:  # 部分 GPU 可能对 CUDA 不可访问
            print(f"\n--- GPU {i}: 不可访问 ---")
            print(f"  原因: {short_error(exc)}")
            continue

        usable.append(i)
        print(f"\n--- GPU {i}: {props.name} ---")
        print(f"  显存总量:           {total_mem / 1024**3:.1f} GiB")
        print(f"  当前空闲显存:       {free_mem / 1024**3:.1f} GiB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  多处理器数量(SM):    {props.multi_processor_count}")

    if not usable:
        print("\n未找到任何可用的 GPU。")
        return

    # 在第一个可用 GPU 上做一次真实计算，确认张量能在 GPU 上执行
    device = torch.device("cuda", usable[0])
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    c = a @ b
    torch.cuda.synchronize()
    print(f"\nGPU 矩阵乘法测试:    通过（设备 cuda:{usable[0]}，结果形状 {tuple(c.shape)}）")


if __name__ == "__main__":
    main()
