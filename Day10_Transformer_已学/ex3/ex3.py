"""Day 10 实验三：在自回归推理 Demo 中加入 KV Cache。

核心思想：
    Prefill 阶段处理完整 Prompt，缓存每层（本例只有一层）的 K、V；
    Decode 阶段每次只输入上一步新生成的 1 个 token 的 id，
    模型只为这 1 个位置计算 Q/K/V，再把新 K/V 追加到缓存后面，
    用当前 Q 与「历史 K/V + 新 K/V」做 Attention。
    历史位置的投影和 Attention 计算因此不再重复。

与 ex2 的模型结构完全一致：Embedding -> 单层因果自注意力 + 残差 -> LM Head。

运行：python ex3.py
"""

import math

import torch
from torch import nn


def attention(q, k, v):
    """缩放点积注意力。

    q: [B, H, T, D]，k/v: [B, H, S, D]（S >= T）。
    当 q 是末尾 T 个位置时，其绝对位置为 S-T ... S-1；
    因此 Prefill（T=S）和单 token Decode（T=1，S=历史长度+1）都能正确掩码。
    """
    t, s = q.size(-2), k.size(-2)
    assert s >= t
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    q_pos = torch.arange(s - t, s, device=q.device)
    k_pos = torch.arange(s, device=q.device)
    future = k_pos[None, :] > q_pos[:, None]
    scores = scores.masked_fill(future, -torch.inf)
    return scores.softmax(dim=-1) @ v


class TinyLM(nn.Module):
    def __init__(self, vocab=100, hidden=128, heads=4):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.head_dim = hidden // heads
        self.embedding = nn.Embedding(vocab, hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, ids, past=None, use_cache=True):
        """前向推理。

        ids: [B, T]  本次输入（Prefill 时为完整 Prompt，之后为 1 个新 token）
        past: None 或 (k_cache, v_cache)，形状均为 [B, H, S_past, D]
        返回:
            logits: [B, vocab]  最后一个输入位置的 logits
            new_cache: (k, v) 形状 [B, H, S_past + T, D]，或 use_cache=False 时为 None
        """
        x = self.embedding(ids)  # [B, T, hidden]
        b, t, h = x.shape

        def split(z):
            return z.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = map(split, self.qkv(x).chunk(3, dim=-1))  # [B, H, T, D]

        # 把历史 K/V 拼到当前 K/V 前面（序列维是第 2 维）
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)

        out = attention(q, k, v)  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(b, t, h)
        x = x + self.proj(out)
        logits = self.lm_head(x[:, -1, :])  # 只取最后一个位置的 logits
        return logits, ((k, v) if use_cache else None)


@torch.inference_mode()
def generate(model, prompt, steps, use_cache=True, verbose=True):
    """自回归生成（贪心解码），可选择是否使用 KV Cache。"""
    ids = prompt
    cache = None
    for step in range(1, steps + 1):
        if use_cache and cache is not None:
            current = ids[:, -1:]  # Decode：只输入最新的 1 个 token
        else:
            current = ids           # 无缓存，或 Prefill：输入完整序列
        logits, cache = model(current, past=cache if use_cache else None,
                              use_cache=use_cache)
        next_token = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)
        if verbose:
            cache_len = cache[0].size(2) if cache is not None else 0
            print(f"step {step:2d} | 本次输入 {current.size(1):2d} tokens | "
                  f"预测 token {next_token.item():3d} | 缓存长度 {cache_len:2d}")
    return ids


@torch.inference_mode()
def check_cache(model, ids):
    """检查有缓存与无缓存的 logits 是否一致，以及缓存长度是否正确增长。"""
    prompt_len = 4
    expected_ids = ids[:, :prompt_len]
    # Prefill：一次处理前 4 个 token，建立初始缓存
    _, cache = model(expected_ids)
    assert cache[0].size(2) == cache[1].size(2) == prompt_len

    for end in range(prompt_len + 1, ids.size(1) + 1):
        # 无缓存：对完整前缀做一次前向，取最后位置 logits
        expected_logits, _ = model(ids[:, :end], use_cache=False)
        # 有缓存：只输入新增的 1 个 token，同时读取/追加缓存
        actual_logits, cache = model(ids[:, end - 1:end], past=cache)
        assert cache[0].size(2) == cache[1].size(2) == end
        torch.testing.assert_close(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)

    print(f"检查通过：逐步 Decode 的 logits 与完整前向一致，"
          f"缓存长度正确增长到 {ids.size(1)}\n")


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device,
          "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "\n")

    vocab, hidden, heads = 100, 128, 4
    model = TinyLM(vocab, hidden, heads).eval().to(device)

    prompt_len, gen_steps = 8, 10
    prompt = torch.randint(vocab, (1, prompt_len), device=device)
    print("Prompt token ids:", prompt[0].tolist())
    print("开始带 KV Cache 的自回归生成（step 1 为 Prefill，之后为 Decode）：")

    output = generate(model, prompt, gen_steps, use_cache=True)

    print("\nPrompt token ids:", prompt[0].tolist())
    print("生成 token ids:", output[0, prompt_len:].tolist())
    print("完整序列长度:", output.size(1))
    print("全程累计处理的位置数:",
          prompt_len + (gen_steps - 1),
          "（无缓存时需", sum(prompt_len + s for s in range(gen_steps)), "）\n")

    # 用固定输入验证缓存逻辑
    check_cache(model, torch.randint(vocab, (1, 12), device=device))


if __name__ == "__main__":
    main()
