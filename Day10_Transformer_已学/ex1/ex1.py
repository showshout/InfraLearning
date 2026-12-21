"""Day 10 实验一：实现简化版 Attention。

包含：
1. attention(q, k, v, causal)：缩放点积注意力（[B, H, T, D]）。
2. SimpleAttention：带 W_Q / W_K / W_V 投影的多头注意力，支持 MHA / GQA / MQA。
3. 验证：
   - 复现文档第 3 节“小明、小红、她”的手算结果；
   - 与 PyTorch 官方 F.scaled_dot_product_attention 对齐；
   - 检查因果性（未来 token 不影响前面的输出）和 GQA 头共享。

运行：python ex1.py
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def attention(q, k, v, causal=True):
    """缩放点积注意力。

    形状约定（与文档第 5 节一致）：
        q: [B, H, T, D]  当前查询（T 个位置）
        k: [B, H, S, D]  全部可见的 key
        v: [B, H, S, D]  与 k 一一对应的 value
    当 q 只有末尾 T 个位置时，其绝对位置为 S-T ... S-1；
    causal 掩码只屏蔽 key_pos > query_pos 的位置。
    """
    t, s = q.size(-2), k.size(-2)
    assert s >= t, "key 序列长度不能短于 query 序列长度"

    # 1. QK^T / sqrt(D)：每个 query 与所有可见 key 打分
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))

    # 2. 因果掩码：query 位置 i 只能看到 key 位置 <= i
    if causal:
        q_pos = torch.arange(s - t, s, device=q.device)
        k_pos = torch.arange(s, device=q.device)
        future = k_pos[None, :] > q_pos[:, None]
        scores = scores.masked_fill(future, -torch.inf)

    # 3. 按行 softmax 得到注意力权重，再对 V 加权求和
    weights = scores.softmax(dim=-1)
    return weights @ v


def repeat_kv(x, num_heads):
    """GQA：把 [B, H_kv, S, D] 的 KV 头复制到 num_heads 个 Q 头。"""
    h_kv = x.size(1)
    assert num_heads % h_kv == 0
    if h_kv == num_heads:
        return x
    repeats = num_heads // h_kv
    # 每组连续 repeat 次：Q 头 0-3 用 KV 头 0，Q 头 4-7 用 KV 头 1 ...
    return x.repeat_interleave(repeats, dim=1)


class SimpleAttention(nn.Module):
    """简化版多头自注意力：只有 Q/K/V 投影 + 可选输出投影。

    num_kv_heads 等于 num_heads 时是 MHA，为 1 时是 MQA，介于两者之间是 GQA。
    """

    def __init__(self, hidden=512, num_heads=8, num_kv_heads=None):
        super().__init__()
        assert hidden % num_heads == 0
        num_kv_heads = num_kv_heads or num_heads
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden // num_heads

        self.w_q = nn.Linear(hidden, num_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x, causal=True):
        # x: [B, S, hidden]
        b, s, _ = x.shape

        def split(z, heads):
            # [B, S, H*D] -> [B, S, H, D] -> [B, H, S, D]
            return z.reshape(b, s, heads, self.head_dim).transpose(1, 2)

        q = split(self.w_q(x), self.num_heads)
        k = split(self.w_k(x), self.num_kv_heads)
        v = split(self.w_v(x), self.num_kv_heads)

        # GQA/MQA：同一个 KV 头服务多个 Q 头
        k = repeat_kv(k, self.num_heads)
        v = repeat_kv(v, self.num_heads)

        out = attention(q, k, v, causal=causal)  # [B, H, S, D]
        out = out.transpose(1, 2).reshape(b, s, -1)  # 合并多头 -> [B, S, hidden]
        return self.w_o(out)


def check_hand_calculation():
    """复现文档第 3 节手算示例。"""
    torch.set_printoptions(precision=6)

    x = torch.eye(3, dtype=torch.float32)  # 小明、小红、她
    w_q = x.new_tensor([[0, 1], [1, 1], [1, 0]])
    w_k = x.new_tensor([[0, 1], [4, 0], [1, 0]])
    w_v = x.new_tensor([[10, 0], [0, 10], [2, 2]])

    # 单头，补齐 B 和 H 维度：[3, 2] -> [1, 1, 3, 2]
    q, k, v = (x @ w for w in (w_q, w_k, w_v))
    out = attention(q[None, None], k[None, None], v[None, None])[0, 0]

    # 第三行“她”的注意力权重与输出
    scores = q[2] @ k.T / math.sqrt(2)
    weights = scores.softmax(dim=-1)
    print("q3 @ K^T / sqrt(2) =", q[2] @ k.T / math.sqrt(2))
    print("“她”的注意力权重 =", weights)
    print("“她”的输出 =", out[2])

    expected_weights = x.new_tensor([0.050133, 0.848192, 0.101675])
    expected_out = x.new_tensor([0.704681, 8.685266])
    torch.testing.assert_close(weights, expected_weights, atol=1e-5, rtol=0)
    torch.testing.assert_close(out[2], expected_out, atol=1e-5, rtol=0)

    # 只改 V：权重不变，输出变化 = 权重 * ΔV
    v2 = v.clone()
    v2[1, 1] = 20
    out2 = attention(q[None, None], k[None, None], v2[None, None])[0, 0]
    delta = out2[2] - out[2]
    torch.testing.assert_close(delta, weights[1] * x.new_tensor([0.0, 10.0]), atol=1e-5, rtol=0)
    print("仅把“小红”的 V 改为 [0,20] 后输出变化 =", delta)
    print("手算示例检查通过\n")


@torch.inference_mode()
def check_against_pytorch():
    """随机输入下与 F.scaled_dot_product_attention 对齐。"""
    torch.manual_seed(0)
    b, h, s, d = 2, 4, 16, 32
    q = torch.randn(b, h, s, d, device="cuda")
    k = torch.randn(b, h, s, d, device="cuda")
    v = torch.randn(b, h, s, d, device="cuda")

    ours = attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)

    # 非因果模式
    ours_nc = attention(q, k, v, causal=False)
    ref_nc = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.testing.assert_close(ours_nc, ref_nc, atol=1e-5, rtol=1e-5)

    # 文档 6.3 的 Decode 形状：T=1，S=9，单个查询可以看到全部 9 个 key
    q_dec = torch.randn(1, h, 1, d, device="cuda")
    k_dec = torch.randn(1, h, 9, d, device="cuda")
    v_dec = torch.randn(1, h, 9, d, device="cuda")
    out_1 = attention(q_dec, k_dec, v_dec, causal=True)
    out_all = attention(q_dec, k_dec, v_dec, causal=False)
    torch.testing.assert_close(out_1, out_all)
    torch.testing.assert_close(
        out_1, F.scaled_dot_product_attention(q_dec, k_dec, v_dec, is_causal=False), atol=1e-5, rtol=1e-5
    )
    print("与 F.scaled_dot_product_attention 对齐检查通过（含 T=1 Decode 情形）\n")


@torch.inference_mode()
def check_causal_property():
    """因果性：修改未来 token，不应影响此前位置的输出。"""
    torch.manual_seed(1)
    attn = SimpleAttention(hidden=64, num_heads=4).eval().to("cuda")
    x = torch.randn(1, 10, 64, device="cuda")
    x_changed = x.clone()
    x_changed[:, 6:] = torch.randn_like(x_changed[:, 6:])

    out1 = attn(x)
    out2 = attn(x_changed)
    torch.testing.assert_close(out1[:, :6], out2[:, :6], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out1[:, 6:], out2[:, 6:])
    print("因果性检查通过（前 6 个位置输出不受后 4 个 token 影响）\n")


@torch.inference_mode()
def check_gqa():
    """MHA / GQA / MQA 形状与数值检查。"""
    torch.manual_seed(2)
    for num_kv_heads in (8, 2, 1):
        attn = SimpleAttention(hidden=64, num_heads=8, num_kv_heads=num_kv_heads).eval().to("cuda")
        x = torch.randn(2, 12, 64, device="cuda")
        out = attn(x)
        assert out.shape == x.shape
        # GQA 应等价于显式复制 KV 头后的普通 MHA
        b, s, _ = x.shape
        d = attn.head_dim
        q = attn.w_q(x).reshape(b, s, 8, d).transpose(1, 2)
        k = attn.w_k(x).reshape(b, s, num_kv_heads, d).transpose(1, 2)
        v = attn.w_v(x).reshape(b, s, num_kv_heads, d).transpose(1, 2)
        k = k.repeat_interleave(8 // num_kv_heads, dim=1)
        v = v.repeat_interleave(8 // num_kv_heads, dim=1)
        ref = attention(q, k, v).transpose(1, 2).reshape(b, s, -1)
        torch.testing.assert_close(out, attn.w_o(ref), atol=1e-5, rtol=1e-5)
        print(f"num_heads=8, num_kv_heads={num_kv_heads}: 输出形状 {tuple(out.shape)}，检查通过")
    print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("未检测到 CUDA，仅在 CPU 上运行手算示例")
        check_hand_calculation()
    else:
        print("device:", torch.device("cuda"),
              "|", torch.cuda.get_device_name(0), "\n")
        check_hand_calculation()
        check_against_pytorch()
        check_causal_property()
        check_gqa()
