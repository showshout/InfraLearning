# Day 10｜从 Q、K、V 理解 Transformer 推理与 KV Cache

**AI Infra 实习备战 · 推理方向 · 建议用时 5.5 小时**

今天跟着一个 token 走完一次 Attention 计算。先看它从哪些位置读取信息，再看下一次生成时，哪些结果值得留在显存里。

| 复习目标 | 对应章节 |
|---|---|
| 看懂 Q、K、V 的职责和来源 | 1–2 |
| 从点积手算到 Attention 输出，用 PyTorch 复现 | 3–4 |
| 看懂多头张量形状、因果掩码和增量推理 | 5–6 |
| 估算显存、区分算力和带宽瓶颈、读懂服务指标 | 7–8 |
| 动手比较有无缓存的推理过程，衔接 PagedAttention | 9–10 |
| 面试自测与复习便利贴 | 11 |

## 1. 每个 token 都有三种角色

> 小明把苹果递给小红，因为她很饿。

读到“她”时，人会结合前文判断这个代词指谁。模型在处理“她”这个位置时，也可以从前文提取信息。为了看清一次计算，下面只保留“小明、小红、她”三个位置，假设每个位置对应一个 token，只观察一层里的一个注意力头。

想象你在图书馆查 CUDA 编程资料。你输入的查询、各本书的检索特征和最终阅读的内容，分别对应三种向量。

| 向量 | 图书馆中的对应物 | 在 Attention 中做什么 |
|---|---|---|
| Q，Query，查询 | 搜索词“CUDA 并行编程” | 当前这个位置用什么特征去查询 |
| K，Key，键 | 每本书的标题、分类和关键词 | 每个可见位置用什么特征参与匹配 |
| V，Value，值 | 书中的内容 | 每个位置向输出提供什么信息 |

**Q 与 K 决定各位置的权重，V 决定每个位置实际贡献的内容。** 一次注意力计算可以同时融合多个位置的信息。

```text
位置          从自己的隐藏状态生成           计算“她”这一行时用到
小明          q₁   k₁   v₁                  k₁   v₁
小红          q₂   k₂   v₂                  k₂   v₂
她            q₃   k₃   v₃             q₃   k₃   v₃
```

“小明”和“小红”也有自己的查询向量。在处理整个输入序列时，模型会分别用它们计算第一行和第二行的输出。只计算第三行时，用一个查询 $q_3$ 就够了。

> 这是用来解释信息流的例子。真实分词器可能把人名拆开。下面的数值来自人为构造，注意力权重也不能直接当作代词指向某人的概率。

## 2. Q、K、V 从哪里来

在某层 Attention 的输入端，把每个位置的隐藏向量按行叠起来，就得到矩阵 $X$。第一层的输入来自词嵌入等处理，更深层的输入已经融合了前面各层的信息。这里暂时省略归一化、位置编码和偏置。

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

```text
                       ┌─ 乘 W_Q ─→ qᵢ  用来查询
同一个位置的向量 xᵢ ───┼─ 乘 W_K ─→ kᵢ  用来匹配
                       └─ 乘 W_V ─→ vᵢ  用来传递信息
```

同一层的不同位置使用同一套投影权重。三个投影允许模型分别学习“怎样查询”“怎样被找到”和“提供什么内容”。训练时，预测误差通过反向传播更新投影权重。推理时，权重固定，输入变化会产生不同的 Q、K、V。

| 对象 | 性质 | 典型生命周期 |
|---|---|---|
| $W_Q,W_K,W_V$ | 训练得到的模型参数 | 模型加载后可供不同请求复用 |
| $Q$ | 当前输入产生的查询向量 | 当前查询完成后，后续常规解码无需保留它 |
| $K,V$ | 当前输入产生的键和值向量 | 后续位置还会访问，通常随请求缓存 |

**手算一次投影。** 取“小红”的输入 $x_2=[0,1,0]$，给出键投影矩阵

$$
W_K=\begin{bmatrix}0&1\\4&0\\1&0\end{bmatrix}.
$$

于是 $k_2=0[0,1]+1[4,0]+0[1,0]=[4,0]$。这里特意使用独热向量，方便直接看出它选中了矩阵的第二行。真实隐藏向量通常是稠密的，会对多行作线性组合。

## 3. 手算“她”的一次 Attention

先固定三组二维向量。表中同一行的 K 和 V 必须配对使用。

| 位置 | Q | K | V |
|---|---|---|---|
| 1 小明 | [0, 1] | [0, 1] | [10, 0] |
| 2 小红 | [1, 1] | [4, 0] | [0, 10] |
| 3 她 | [1, 0] | [1, 0] | [2, 2] |

### 3.1 用 Q 和 K 打分

取 $q_3=[1,0]$，依次与三个键做点积。

| 匹配对象 | 点积过程 | 原始分数 |
|---|---|---:|
| 小明 | $1\times0+0\times1$ | 0 |
| 小红 | $1\times4+0\times0$ | 4 |
| 她 | $1\times1+0\times0$ | 1 |

因此 $q_3K^\top=[0,4,1]$。从几何上看，$q\cdot k=\lVert q\rVert\lVert k\rVert\cos\theta$。方向和长度都会影响分数。本例的 $k_2$ 与 $k_3$ 方向相同，$k_2$ 更长，所以得分更高。

### 3.2 缩放、掩码与 Softmax

头维度 $d_k=2$，先将点积分数除以 $\sqrt{2}$，得到 $[0,2.828427,0.707107]$。当各维分量近似独立、方差接近 1 时，点积方差会随维度增长。缩放可以缓解分数过大导致 Softmax 过早集中在少数位置的问题。

因果掩码让每个位置只能访问自己和过去。下面的行代表 Query，列代表 Key。掩码加到分数上，负无穷对应的权重会变成 0。

```text
             小明     小红      她
小明           0       −∞      −∞
小红           0        0      −∞
她             0        0       0
```

第三行没有被屏蔽的位置。对这一行做 Softmax，即将各项取指数后除以指数之和。

$$
a_{3j}=\frac{\exp(s_{3j})}{\sum_{m=1}^{3}\exp(s_{3m})},
\qquad a_3\approx[0.050133,0.848192,0.101675].
$$

### 3.3 用权重融合 V

现在有了三个权重，但还没有得到二维输出。把每个权重乘到对应位置的 V 上，再逐维相加。

| 来源 | 权重 | V | 对输出的贡献（约） |
|---|---:|---|---|
| 小明 | 0.050133 | [10, 0] | [0.50133, 0] |
| 小红 | 0.848192 | [0, 10] | [0, 8.48192] |
| 她 | 0.101675 | [2, 2] | [0.20335, 0.20335] |

$$
o_3=a_{31}v_1+a_{32}v_2+a_{33}v_3
\approx [0.704681,\ 8.685266].
$$

上式用未舍入的权重计算，最后再取近似值。输出的第二个分量较大，主要来自“小红”的 V。这仍是一个注意力头的输出向量，后面还有多头拼接、输出投影、残差连接等计算。

把所有查询行放在一起，就得到标准的缩放点积注意力公式。

$$
A=\operatorname{softmax}_{\text{按行}}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),
\qquad O=AV.
$$

### 3.4 改一个量，观察结果

| 只改变当前 Q，固定 K、V | 三个位置的权重 | 输出向量 |
|---|---|---|
| [1, 0] | [0.0501, 0.8482, 0.1017] | [0.7047, 8.6853] |
| [0, 4] | [0.8943, 0.0529, 0.0529] | [9.0486, 0.6343] |
| [0, 0] | [1/3, 1/3, 1/3] | [4, 4] |

再做一个反向实验。固定 Q、K，只把“小红”的 V 从 $[0,10]$ 改成 $[0,20]$。注意力权重保持不变，输出的第二维会增加约 $0.848192\times10=8.48192$。这个实验最容易看出 K 和 V 的分工。

## 4. PyTorch 实验一｜复现手算结果

在安装了 PyTorch 的环境中，将下面的代码保存为 `qkv_demo.py`，执行 `python qkv_demo.py`。CPU 即可运行。

```python
import math
import torch

torch.set_printoptions(precision=6)
X = torch.eye(3, dtype=torch.float64)

# 每一行按“小明、小红、她”的顺序排列
W_Q = X.new_tensor([[0, 1], [1, 1], [1, 0]])
W_K = X.new_tensor([[0, 1], [4, 0], [1, 0]])
W_V = X.new_tensor([[10, 0], [0, 10], [2, 2]])
Q, K, V = X @ W_Q, X @ W_K, X @ W_V

scale = math.sqrt(Q.size(-1))
scores = Q @ K.T / scale
future = torch.ones(3, 3, dtype=torch.bool).triu(1)
A = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
O = A @ V
print("Q, K, V", Q, K, V, sep="\n")
print("全部注意力权重", A)
print("第三行输出", O[2])

torch.testing.assert_close(A.sum(-1), X.new_ones(3))
torch.testing.assert_close(
    O[2], X.new_tensor([0.704681, 8.685266]), atol=1e-6, rtol=0
)

for query in ([1, 0], [0, 4], [0, 0]):
    q = X.new_tensor(query)
    weights = (q @ K.T / scale).softmax(-1)
    print("Q =", query, "权重 =", weights, "输出 =", weights @ V)

V2 = V.clone()
V2[1, 1] = 20
print("只改 V 后输出的变化", A[2] @ V2 - O[2])
```

读代码时可以停在 `A @ V` 这一行。矩阵 A 的每一行都有三个权重，V 有三行、两列，结果 O 有三行、两列。**每个 Query 产生一个输出向量，输出维度由 V 的最后一维决定。**

## 5. 从二维向量到真实模型的多头张量

约定 $B$ 为批大小，$S$ 为序列长度，$H_q$ 为 Query 头数，$H_{kv}$ 为 KV 头数，$D$ 为每个头的维度。以下采用常见的逻辑布局 `[B, H, S, D]`，实际推理框架可以采用不同的物理布局。

### 5.1 MHA 的维度变换

假设 $B=1$，$S=4$，隐藏维度为 4096，$H_q=H_{kv}=32$，$D=128$。

```text
X                              [1, 4, 4096]
每个投影矩阵 W                   [4096, 4096]
线性投影后的 Q、K、V 各自         [1, 4, 4096]
reshape 拆分 32 个头             [1, 4, 32, 128]
transpose(1, 2)                [1, 32, 4, 128]
Q @ K.transpose(-2, -1)        [1, 32, 4, 4]
Softmax 后与 V 相乘              [1, 32, 4, 128]
换回维度顺序并合并多个头           [1, 4, 4096]
```

每个头都独立做一次第 3 节的计算。多头提供了多个表示空间，具体学到什么关系由训练决定。注意 `nn.Linear` 的权重存储形状为 `[out_features, in_features]`，数学写法 $XW$ 中的 $W$ 对应它的转置。

### 5.2 MHA、GQA、MQA 的区别

固定 32 个 Q 头，保持层数、每头维度、序列长度和缓存精度相同。

| 结构 | KV 头数 | 一组 K/V 服务几个 Q 头 | 相对缓存大小 |
|---|---:|---:|---:|
| MHA，多头注意力 | 32 | 1 | 100% |
| GQA，分组查询注意力 | 8 | 4 | 25% |
| MQA，多查询注意力 | 1 | 32 | 3.125% |

GQA 示例中，K 和 V 的投影输出维度都是 $8\times128=1024$，Q 仍为 4096。计算时，Q 头 0–3 使用第 0 组 K/V，Q 头 4–7 使用第 1 组，依此类推。缓存按实际 KV 头数计算。Q 头数仍为 32，核心注意力打分的计算量不会随缓存大小同比例减少。

## 6. 从自回归生成理解 KV Cache

### 6.1 第一个输出 token 何时进入缓存

普通自回归生成依赖已经产生的 token。设提示词为 A、B、C，接下来要生成 D、E、F。每次前向传播结束后，模型根据最后一个位置的 logits 选择下一个 token。

| 本轮阶段 | 无缓存时的输入 | 有缓存时的输入 | 本轮完成后已缓存的位置 | 刚预测的 token |
|---|---|---|---|---|
| Prefill | A B C | A B C | A B C | D |
| Decode 1 | A B C D | D | A B C D | E |
| Decode 2 | A B C D E | E | A B C D E | F |

**预测出 D 时，缓存里只有 A、B、C。** 下一轮把 D 输入模型，才会在各层计算并写入 D 的 K/V。若生成到 F 就停止，通常无需再单独为 F 做一次前向传播。

### 6.2 为什么只保留 K 和 V

在标准因果自注意力中，位置 1–3 看不到后加入的位置 4。只要模型、前缀和位置等条件不变，历史位置的隐藏状态及 K/V 就可复用。第 4 个位置的计算为

$$
o_4=\operatorname{softmax}\left(
\frac{q_4[k_1,k_2,k_3,k_4]^\top}{\sqrt{D}}
\right)[v_1,v_2,v_3,v_4].
$$

方括号表示把各向量按行堆叠。式子中只有 $q_4$，下一步只需要 $q_5$。历史 Q 已经完成各自的查询任务，而历史 K/V 仍要参与后续计算。

每层有自己的隐藏状态和投影权重，所以标准 Transformer **每个自注意力层都保存自己的一对 K/V**。缓存使得模型可以跳过历史位置的投影、MLP 等计算，但新查询依然要访问历史 K/V。

### 6.3 对照 Prefill 与 Decode 的张量

采用 MHA，Prompt 长度为 1024，批大小为 1，32 个头，每头 128 维。

| 张量 | Prefill | 第一次单 token Decode |
|---|---|---|
| 本次 Q | [1, 32, 1024, 128] | [1, 32, 1, 128] |
| 本次新 K 或 V | [1, 32, 1024, 128] | [1, 32, 1, 128] |
| 追加后完整 K 或 V | [1, 32, 1024, 128] | [1, 32, 1025, 128] |
| 逻辑分数矩阵 | [1, 32, 1024, 1024] | [1, 32, 1, 1025] |

对单个头而言，全局 Attention 核心计算在 Prefill 阶段为 $O(S^2D)$，有缓存的单步 Decode 为 $O(SD)$。高效内核可以分块计算，逻辑分数矩阵的形状不代表必须在显存中完整保存它。

**掩码陷阱。** 当查询只有 1 个、键有 9 个时，当前查询的绝对位置是 8，可以看到位置 0–8。对 `[1, 9]` 直接使用左上角对齐的下三角掩码会只留下第一个键。对于没有填充、没有未来位置的单步解码，全部有效键都可见。分块追加多个 token 时可用 `q_pos = past_len + i` 与 `k_pos <= q_pos` 判断。

## 7. 显存到底花在哪里

### 7.1 从单个 token 推到整批请求

每个位置、每一层有 K 和 V 两份数据，各有 $H_{kv}\times D$ 个元素。设 $L$ 为自注意力层数，$P$ 为每个缓存元素的字节数。

$$
M_{\text{每个 token}}=2L H_{kv}DP
$$

等长请求的缓存字节数为

$$
M_{\text{KV}}=2LBSH_{kv}DP.
$$

请求长度不同时，用 $\sum_i S_i$ 替换 $BS$，可得到未共享、未填充的逻辑数据量。FP32 每元素 4 字节，FP16 和 BF16 为 2 字节，FP8 和 INT8 为 1 字节。实际分配量还受分页、量化元数据、对齐、前缀共享和分片方式影响。

假设一个 GQA 模型有 32 层、8 个 KV 头、每头 128 维，缓存为 BF16。一个 token 在所有层需要 $2\times32\times8\times128\times2=131072$ 字节，即 **128 KiB**。

| 每条请求的缓存长度 | 单请求 KV Cache | 16 条等长请求 |
|---:|---:|---:|
| 1,024 | 128 MiB | 2 GiB |
| 4,096 | 512 MiB | 8 GiB |
| 8,192 | 1 GiB | 16 GiB |
| 32,768 | 4 GiB | 64 GiB |
| 131,072 | 16 GiB | 256 GiB |

用下面的代码替代交互计算器。修改 `kv_heads`、`lengths` 和 `bytes_per_element` 就能估算不同配置。

```python
def kv_gib(lengths, layers=32, kv_heads=8, head_dim=128,
           bytes_per_element=2):
    per_token = 2 * layers * kv_heads * head_dim * bytes_per_element
    return per_token * sum(lengths) / 2**30

for heads in (32, 8, 1):
    print(heads, "KV heads:", kv_gib([4096] * 16, kv_heads=heads), "GiB")
# 32、8、1 个 KV 头时分别为 32、8、1 GiB
```

7B 参数的 FP16 权重约占 14 GB，折合约 13.04 GiB。加上上例的 8 GiB 缓存已达到约 21.04 GiB，还需为激活值、临时工作区、运行时和显存碎片预留空间。模型权重精度与 KV 缓存精度可以分别设置。

### 7.2 缓存放在哪里

KV Cache 由推理框架管理，通常长期驻留 GPU 全局显存，需要跨越多次 Kernel Launch。执行 Attention 时，内核按需加载数据，借助 L2、共享内存和寄存器完成计算。部分系统也允许把暂时不用的块转移到主机内存。

这里要分清两种缓存。CPU/GPU 硬件缓存由硬件按地址缓存数据，KV Cache 则由软件决定保留哪些模型中间结果、何时分配和释放。

## 8. GPU 性能与用户体验

### 8.1 低批量 Decode 为什么常受显存带宽限制

回顾 Day 9 的算术强度 $AI=\text{FLOPs}/\text{搬运字节数}$。考虑线性层 $Y=XW$，$W$ 为 $4096\times4096$ 的 FP16 矩阵。只计算权重读一次的流量，忽略输入、输出和其他开销，将一次乘加计为两次浮点运算。

| 当前一起处理的 token 数 | 权重读取量 | 计算量 | 简化算术强度 |
|---:|---:|---:|---:|
| 1024，长 Prompt 的 Prefill | 32 MiB | 34.36 GFLOPs | 1024 FLOPs/Byte |
| 1，单请求 Decode | 32 MiB | 33.55 MFLOPs | 1 FLOP/Byte |

Prefill 时许多位置可以复用同一份权重，常更容易充分利用计算单元。低批量 Decode 每次只为少数位置计算，却仍要读取大量权重。上下文变长后，历史 K/V 读取还会额外占用带宽。

例如，某请求缓存达到 1 GiB，假设每步从显存读取一遍，生成速度为每秒 50 个 token，仅这部分就需要约 50 GiB/s。真实流量取决于内核与缓存命中情况。增大批量、改变精度或采用不同内核都可能改变瓶颈，应结合实测判断。

### 8.2 TTFT、TPOT、ITL 和吞吐量

| 指标 | 测量方式 | 反映的体验 |
|---|---|---|
| TTFT | 首个输出到达时刻减去请求发出时刻 | 多久开始回答 |
| ITL | 两个相邻输出 token 的到达时间差 | 生成是否卡顿 |
| TPOT | 最后和首个 token 的到达时间差除以 $N-1$，要求 $N>1$ | 后续生成平均多快 |
| 端到端延迟 | 请求发出到最后一个输出到达 | 多久完成回答 |
| 输出吞吐量 | 测量窗口内的总输出 token 数除以时长 | 整台服务每秒生成多少 token |

若 TTFT 为 500 ms，TPOT 为 25 ms，输出 200 个 token，则首个之后还有 199 个间隔，端到端耗时约为 $500+199\times25=5475$ ms。后续生成速度约为每秒 40 个 token。

TTFT 还包含排队、分词、网络等开销。增加并发可能提高服务器总吞吐量，同时拉高单请求延迟。对比系统时，应固定输入输出长度、并发和计时口径，并同时查看延迟与吞吐量。

## 9. PyTorch 实验二｜比较有无 KV Cache 的生成过程

将下面完整代码保存为 `kv_cache_demo.py`，运行 `python kv_cache_demo.py`。脚本优先使用 CUDA，也可以在 CPU 上跑小规模例子。

示例只保留 Embedding、单层多头注意力、残差连接和 LM Head。模型随机初始化，省略位置编码、归一化和 MLP，适合验证缓存逻辑。实验用固定前缀比较两种方式的 logits，再比较生成耗时。这里的计时包含 Prefill、逐步生成、Python 调度及拼接开销。

```python
import math
import statistics
import time

import torch
from torch import nn


def attention(q, k, v):
    # q: [B, H, T, D]，k 和 v: [B, H, S, D]
    t, s = q.size(-2), k.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    # 新查询对应完整序列的最后 T 个位置
    q_pos = torch.arange(s - t, s, device=q.device)
    k_pos = torch.arange(s, device=q.device)
    future = k_pos[None, :] > q_pos[:, None]
    scores = scores.masked_fill(future, -torch.inf)
    return scores.softmax(dim=-1) @ v


class TinyLM(nn.Module):
    def __init__(self, vocab=4096, hidden=512, heads=8):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.dim = hidden // heads
        self.embedding = nn.Embedding(vocab, hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, ids, past=None, use_cache=True):
        x = self.embedding(ids)
        b, t, h = x.shape

        def split(z):
            return z.reshape(b, t, self.heads, self.dim).transpose(1, 2)

        q, k, v = map(split, self.qkv(x).chunk(3, dim=-1))
        if past is not None:
            # 第 2 维是序列维度
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        out = attention(q, k, v).transpose(1, 2).reshape(b, t, h)
        x = x + self.proj(out)
        logits = self.lm_head(x[:, -1, :])
        return logits, ((k, v) if use_cache else None)


@torch.inference_mode()
def generate(model, prompt, steps, use_cache):
    ids, cache = prompt, None
    for _ in range(steps):
        # 第一次处理完整 Prompt，之后根据缓存决定输入长度
        current = ids if cache is None else ids[:, -1:]
        logits, cache = model(current, past=cache, use_cache=use_cache)
        token = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, token], dim=1)
    return ids


@torch.inference_mode()
def check_cache(model, ids):
    # 固定同一段输入，避免不同采样结果干扰正确性检查
    _, cache = model(ids[:, :4])
    for end in range(5, ids.size(1) + 1):
        expected, _ = model(ids[:, :end], use_cache=False)
        actual, cache = model(ids[:, end-1:end], past=cache)
        assert cache[0].size(2) == cache[1].size(2) == end
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    print("逐步 logits 和缓存长度检查通过")


def benchmark(run, device, warmup=2, repeats=5):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        run()
        sync()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyLM().eval().to(device)
    print("device", device)
    check_cache(model, torch.randint(4096, (1, 12), device=device))

    if device.type == "cuda":
        lengths, steps = [32, 128, 256, 512, 1024], 32
    else:
        lengths, steps = [32, 128], 8

    print("prompt output no_cache_ms cache_ms speedup")
    for n in lengths:
        prompt = torch.randint(4096, (1, n), device=device)
        plain = benchmark(lambda: generate(model, prompt, steps, False), device)
        cached = benchmark(lambda: generate(model, prompt, steps, True), device)
        print(n, steps, round(plain, 3), round(cached, 3), round(plain / cached, 2))
```

### 9.1 怎样读实验结果

1. 先看 `check_cache`。同一个前缀下，完整前向传播与增量前向传播的最后位置 logits 应当在浮点误差范围内相近。若误差明显，先检查掩码的绝对位置与 K/V 拼接维度。
2. 检查缓存长度。输入 4 个位置后长度为 4，此后每次输入 1 个位置，长度就增加 1。
3. 记录设备、精度、Prompt 长度和生成长度。加速比为无缓存耗时除以有缓存耗时。小模型和短序列可能受 Python 调度、内核启动和复制开销影响。
4. 需要单独测 Decode 时，在计时外完成 Prefill，固定起始缓存长度，并保证各轮使用相同输入。这里的整段生成耗时不能直接当作线上 TTFT 或 TPOT。

| GPU 实验记录 | 生成长度 | 无缓存中位数（ms） | 有缓存中位数（ms） | 加速比 |
|---:|---:|---:|---:|---:|
| 32 | 32 | — | — | — |
| 128 | 32 | — | — | — |
| 256 | 32 | — | — | — |
| 512 | 32 | — | — | — |
| 1024 | 32 | — | — | — |

表格留作实测。第 3 节的数值是根据给定矩阵计算的结果，本文未提供 GPU 实测数据。

### 9.2 进阶实验｜去掉每步的历史复制

上面的 `torch.cat` 便于展示追加过程，但它会分配新张量并复制旧数据。可以在 Prefill 后预分配容量，再按当前位置写入。以下片段假设整批序列等长，`k0, v0` 来自 Prefill，`k_new, v_new` 是下一步产生的 K/V。

```python
b, h, pos, d = k0.shape
capacity = pos + 128
k_buf = k0.new_empty((b, h, capacity, d))
v_buf = v0.new_empty((b, h, capacity, d))
k_buf[:, :, :pos, :] = k0
v_buf[:, :, :pos, :] = v0

# 每次追加时只写新位置，避免读取未初始化的容量
end = pos + k_new.size(2)
assert end <= capacity
k_buf[:, :, pos:end, :] = k_new
v_buf[:, :, pos:end, :] = v_new
pos = end
out = attention(q_new, k_buf[:, :, :pos, :], v_buf[:, :, :pos, :])
```

这样可以省去反复复制，却需要提前决定容量。当很多请求都按最大长度预留显存，而实际长度差异很大时，可同时接纳的请求数便会受到影响。

## 10. 论文阅读｜PagedAttention 怎样管理缓存

阅读 [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) · [论文 PDF](https://arxiv.org/pdf/2309.06180) · [vLLM 技术博客](https://vllm.ai/blog/2023-06-20-vllm)。

| 阅读位置 | 带着问题阅读 |
|---|---|
| 第 1 节 Introduction | 为什么缓存空间利用率会限制并发和吞吐量？ |
| 第 2 节 Background | 一个请求何时初始化缓存，何时逐步扩展？批处理为什么有用？ |
| 第 3 节 Memory Challenges | 哪些空间已经分配却还没有保存有效 token？ |
| 选读第 4 节 | 逻辑位置怎样映射到物理 KV 块？ |

### 10.1 先算空间利用率

三个请求当前分别使用 3、6、2 个 token。如果各预留 8 个位置，共预留 24 个，实际存有数据的只有 11 个，当前利用率约为 45.8%。

若按每块 4 个位置按需分配，则三个请求分别需要 1、2、1 块，共 16 个位置，利用率为 68.75%。本例忽略块表开销，没有前缀共享。每个请求的最后一块仍可能有空位。

### 10.2 再手算一次地址映射

假设一个请求已有 10 个 token，块大小为 4，块表为 `[5, 1, 6]`。从 0 开始计数。

| 逻辑块号 | token 位置 | 物理块号 |
|---:|---|---:|
| 0 | 0、1、2、3 | 5 |
| 1 | 4、5、6、7 | 1 |
| 2 | 8、9，另有两个空位 | 6 |

访问位置 9 时，逻辑块号为 `9 // 4 = 2`，块内偏移为 `9 % 4 = 1`。查表得到 `block_table[2] = 6`，因此从物理块 6 的偏移 1 读取对应数据。下一次追加位置 10 时，可直接写入物理块 6 的偏移 2。

这与 Day 4 的虚拟内存分页有相似之处。这里的块表由推理框架和 Attention 内核使用。Day 7 的 CUDA Thread Block 组织线程执行，KV Cache Block 组织缓存数据，两者没有一一对应关系。

## 11. 复习与面试自测

### 11.1 先合上答案，试着口述

| 问题 | 核心答案 |
|---|---|
| 为什么每个位置都需要 Q、K、V？ | 查询、参与匹配、提供信息分别由三个投影承担。 |
| 固定 Q、K，只改变 V，会怎样？ | 当前头的注意力权重不变，输出随 V 的变化加权改变。 |
| 为什么不缓存历史 Q？ | 计算新位置只查询当前 Q，需要与全部有效 K/V 交互。 |
| 为什么缓存要分层保存？ | 不同层的隐藏状态和投影权重各不相同。 |
| 输入 1024 个 token 后刚采样出第一个输出，缓存多长？ | 1024。第一个输出还没作为输入完成下一次前向传播。 |
| KV 头从 32 减到 8，其他条件固定，缓存变多大？ | 原来的四分之一，Q 头数量可以保持不变。 |
| 有了缓存，单步全局 Attention 是常数时间吗？ | 仍需访问随历史长度增长的 K/V，单头核心计算为 $O(SD)$。 |
| 低批量 Decode 为什么常受带宽限制？ | 权重可复用的 token 少，长上下文还会增加历史 K/V 的读取量。 |
| 怎样区分 TTFT 和 TPOT？ | 前者衡量首个输出前的等待，后者衡量后续输出的平均间隔。 |
| PagedAttention 如何减少预留浪费？ | 以固定大小的块按需分配，用块表连接逻辑位置与物理存储。 |

### 11.2 今天的学习安排

- [ ] **45 分钟**　用“小明、小红、她”手算第三行 Attention，完成只改 Q 和只改 V 的实验。
- [ ] **30 分钟**　写出 MHA、GQA、MQA 的头数与张量形状。
- [ ] **45 分钟**　画出 Prefill 与两步 Decode，标出每一步已经缓存的位置。
- [ ] **30 分钟**　独立推导显存公式，手算一次 TTFT、TPOT 和总耗时。
- [ ] **90 分钟**　运行 PyTorch 实验，比较 logits 并记录耗时。
- [ ] **60 分钟**　阅读 PagedAttention 前三节，手算一次逻辑块到物理块的映射。
- [ ] **30 分钟**　不看笔记回答上面的面试题。

### 11.3 复习便利贴

> **Q 用来查，K 用来匹配，V 提供被加权融合的信息。**
>
> $Q=XW_Q$，$K=XW_K$，$V=XW_V$。投影矩阵是模型参数，Q、K、V 是随输入产生的中间结果。
>
> $A=\mathrm{softmax}((QK^\top)/\sqrt{d_k}+M)$，$O=AV$。
>
> Prefill 建立历史缓存并产生首个输出。单步 Decode 处理新位置，读取历史 K/V，再把新 K/V 留给后续位置。
>
> KV 缓存字节数 = 2 × 层数 × 已缓存 token 总数 × KV 头数 × 头维度 × 每元素字节数。
>
> **排查推理性能时，先分清首个输出等待、逐 token 延迟和系统吞吐量，再结合形状、计算量与访存量定位瓶颈。**

