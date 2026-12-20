"""Day 10 实验二：不使用 KV Cache 的自回归推理 Demo。

核心思想：
    每一步都把「Prompt + 已生成的全部 token」完整输入模型，
    只取最后一个位置的 logits 预测下一个 token，再拼回输入序列。
    由于没有缓存，历史位置的 Q/K/V 会在每一步被重复计算。

模型结构（与文档第 9 节一致）：
    Embedding -> 单层因果自注意力 + 残差 -> LM Head
    随机初始化，省略位置编码、归一化和 MLP，只用于演示推理流程。

运行：python ex2.py
"""

import math
import time

import torch
from torch import nn


def attention(q, k, v):
    """因果缩放点积注意力，q/k/v: [B, H, S, D]。"""
    s = k.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    future = torch.ones(s, s, dtype=torch.bool, device=q.device).triu(1)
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

    def forward(self, ids):
        """完整前向：ids [B, S] -> 最后一个位置的 logits [B, vocab]。"""
        x = self.embedding(ids)  # [B, S, hidden]
        b, s, h = x.shape

        def split(z):
            return z.reshape(b, s, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = map(split, self.qkv(x).chunk(3, dim=-1))  # [B, H, S, D]
        out = attention(q, k, v)  # [B, H, S, D]
        out = out.transpose(1, 2).reshape(b, s, h)
        x = x + self.proj(out)
        return self.lm_head(x[:, -1, :])  # 只关心最后一个位置


@torch.inference_mode()
def generate_no_cache(model, prompt, steps, verbose=True):
    """无 KV Cache 的自回归生成（贪心解码）。

    prompt: LongTensor [1, P]
    返回完整序列（prompt + 新生成的 steps 个 token）。
    """
    ids = prompt
    for step in range(1, steps + 1):
        # 没有缓存：每步都重新喂入完整序列
        logits = model(ids)
        next_token = logits.argmax(dim=-1, keepdim=True)  # [1, 1]
        ids = torch.cat([ids, next_token], dim=1)
        if verbose:
            print(f"step {step:2d} | 输入长度 {ids.size(1) - 1:2d} | "
                  f"预测 token {next_token.item():3d} | 当前序列长度 {ids.size(1):2d}")
    return ids


@torch.inference_mode()
def check_generation(model, prompt, output):
    """验证生成结果：每一步预测的 token 都等于模型对该前缀的 argmax。

    因为注意力是因果的，训练/推理时对完整序列做一次前向，
    第 i 个位置的 logits 只依赖于前 i 个 token；
    所以在生成第 k 个新 token 时，用前缀 output[:, :prompt_len+k] 重新前向，
    也能得到同一个 next token。
    """
    prompt_len = prompt.size(1)
    for k in range(output.size(1) - prompt_len):
        prefix = output[:, :prompt_len + k]
        pred = model(prefix).argmax(dim=-1)
        assert pred.item() == output[0, prompt_len + k].item(), f"step {k + 1} 不一致"
    # 只传最后一个 token 会丢失上下文，输出与完整前向不同
    full_logits = model(output)
    last_only_logits = model(output[:, -1:])
    assert not torch.allclose(full_logits, last_only_logits)
    print("生成一致性检查通过：每步预测 token 与对应前缀的 argmax 完全一致；"
          "仅传最后一个 token 会丢失上下文\n")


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
    print("开始无 KV Cache 自回归生成：")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    output = generate_no_cache(model, prompt, gen_steps)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print("\nPrompt token ids:", prompt[0].tolist())
    print("生成 token ids:", output[0, prompt_len:].tolist())
    print(f"完整序列长度: {output.size(1)}，耗时: {elapsed_ms:.3f} ms")

    # 统计每一步实际处理的总 token 数，直观看出重复计算
    total_positions = sum(prompt_len + step for step in range(gen_steps))
    # 有缓存时只需处理 prompt 一次 + 每步 1 个新 token
    cached_positions = prompt_len + (gen_steps - 1)
    print(f"无缓存累计处理位置数: {total_positions}（有缓存只需 {cached_positions}）")

    check_generation(model, prompt, output)


if __name__ == "__main__":
    main()
