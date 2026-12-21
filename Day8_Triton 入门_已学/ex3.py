
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    X,
    Y,
    N_COLS,
    STRIDE_0,
    STRIDE_1,
    Y_STRIDE_0,
    Y_STRIDE_1,
    BLOCK_SIZE: tl.constexpr
):
    # 每个 Program 处理一行
    row = tl.program_id(0)

    x_row = X + row * STRIDE_0
    y_row = Y + row * Y_STRIDE_0

    # Online Softmax：分块遍历整行，避免 BLOCK_SIZE 必须覆盖整行
    m = tl.full((), -float("inf"), tl.float32)  # 当前已扫描部分的最大值
    d = tl.full((), 0.0, tl.float32)            # 当前已扫描部分的 exp 和

    for start in range(0, N_COLS, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS

        x = tl.load(
            x_row + cols * STRIDE_1,
            mask=mask,
            other=-float("inf")
        ).to(tl.float32)

        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, block_max)

        # 用新的最大值校正旧的和，再加上当前块的贡献
        d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    # 第二遍：计算 softmax 并写回
    for start in range(0, N_COLS, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS

        x = tl.load(
            x_row + cols * STRIDE_1,
            mask=mask,
            other=-float("inf")
        ).to(tl.float32)

        y = tl.exp(x - m) / d

        tl.store(
            y_row + cols * Y_STRIDE_1,
            y.to(Y.dtype.element_ty),
            mask=mask
        )


def softmax(x):
    assert x.ndim == 2
    assert x.is_cuda
    assert x.is_floating_point()

    M, N = x.shape
    assert M > 0 and N > 0

    # 输出保持连续布局，dtype 与输入一致
    y = torch.empty(
        (M, N),
        device=x.device,
        dtype=x.dtype
    )

    # 每行至少一个 Program；BLOCK_SIZE 不超过 4096，必要时循环
    BLOCK_SIZE = min(triton.next_power_of_2(N), 4096)

    softmax_kernel[(M,)](
        x, y,
        N,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4
    )

    return y


# ==============================
# Test
# ==============================

def test(shape, dtype):
    x = torch.randn(shape, device="cuda", dtype=dtype)

    y_torch = torch.softmax(x, dim=-1)
    y_triton = softmax(x)

    max_err = (y_torch.float() - y_triton.float()).abs().max().item()

    # softmax 输出量级为 1/N，误差容忍度需与 dtype 匹配
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 1e-2

    torch.testing.assert_close(y_torch, y_triton, atol=atol, rtol=rtol)

    print(f"shape={shape}, dtype={dtype}, max_error={max_err:.3e}")


if __name__ == "__main__":
    # 常规形状
    test((1024, 1000), torch.float32)
    test((128, 4096), torch.float16)
    test((64, 151936), torch.float32)  # 列数远大于 BLOCK_SIZE，走分块循环

    # 非连续输入（转置）
    x = torch.randn(500, 300, device="cuda").t()
    torch.testing.assert_close(
        torch.softmax(x, dim=-1),
        softmax(x),
        atol=1e-5,
        rtol=1e-5
    )
    print("non-contiguous input passed")

    # 数值稳定性：大数值输入不应溢出
    x = torch.tensor(
        [[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]],
        device="cuda"
    )
    torch.testing.assert_close(
        torch.softmax(x, dim=-1),
        softmax(x),
        atol=1e-5,
        rtol=1e-5
    )
    print("numerical stability passed")

    print("Test passed!")
