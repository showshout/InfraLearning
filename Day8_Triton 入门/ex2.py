
import torch
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(
    X,
    Y,
    N_COLS,
    STRIDE_0,
    STRIDE_1,
    BLOCK_SIZE: tl.constexpr
):
    # 每个 Program 处理一行
    row = tl.program_id(0)

    # 当前行的列索引
    cols = tl.arange(0, BLOCK_SIZE)

    # 计算内存地址
    pointers = X + row * STRIDE_0 + cols * STRIDE_1

    # 读取一整行
    values = tl.load(
        pointers,
        mask=cols < N_COLS,
        other=0
    ).to(tl.float32)

    # 对当前 Program 中的数据进行求和
    result = tl.sum(values, axis=0)

    # 每个 Program 只写入一个结果
    tl.store(Y + row, result)


def row_sum(x):
    assert x.ndim == 2
    assert x.is_cuda
    assert x.is_floating_point()

    M, N = x.shape

    assert M > 0 and N > 0

    y = torch.empty(
        (M,),
        device=x.device,
        dtype=torch.float32
    )

    BLOCK_SIZE = triton.next_power_of_2(N)

    row_sum_kernel[(M,)](
        x, y,
        N,
        x.stride(0),
        x.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4
    )

    return y


if __name__ == "__main__":
    x = torch.randn(1024, 1000, device="cuda")

    y_torch = torch.sum(x, dim=1)
    y_triton = row_sum(x)

    torch.testing.assert_close(
        y_torch,
        y_triton,
        atol=1e-4,
        rtol=1e-4
    )

    print("Test passed!")
