
import torch
import triton
import triton.language as tl


# ==============================
# Device：GPU Kernel
# ==============================

@triton.jit
def add_kernel(
    X,
    Y,
    Z,
    N,
    BLOCK_SIZE: tl.constexpr
):
    # 1. 获取 Program ID
    pid = tl.program_id(0)

    # 2. 计算全局索引
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.device_print("offsets", offsets)
    # 3. 防止内存越界
    mask = offsets < N

    # 4. 从 Global Memory 读取数据
    x = tl.load(X + offsets, mask=mask, other=0)
    y = tl.load(Y + offsets, mask=mask, other=0)

    # 5. 执行计算
    z = x + y

    # 6. 将结果写回 Global Memory
    tl.store(Z + offsets, z, mask=mask)


# ==============================
# Host：Python Wrapper
# ==============================

def vector_add(x, y):
    assert x.shape == y.shape
    assert x.dtype == y.dtype
    assert x.device == y.device
    assert x.is_cuda and y.is_cuda
    assert x.is_contiguous() and y.is_contiguous()

    # 分配输出 Tensor
    z = torch.empty_like(x)

    N = x.numel()

    if N == 0:
        return z

    BLOCK_SIZE = 1024

    # 计算需要多少个 Program
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    # 启动 GPU Kernel
    add_kernel[grid](
        x, y, z, N,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4
    )

    return z


# ==============================
# Test
# ==============================

if __name__ == "__main__":
    N = 100003

    x = torch.randn(N, device="cuda")
    y = torch.randn(N, device="cuda")

    # PyTorch 实现
    z_torch = x + y

    # Triton 实现
    z_triton = vector_add(x, y)

    # 正确性验证
    torch.testing.assert_close(z_torch, z_triton)

    print("Test passed!")
    print("Maximum error:",
          (z_torch - z_triton).abs().max().item())
