# Day 11｜部署 Hugging Face 模型，建立推理基准

**AI Infra 学习笔记 · 大模型推理 · 单卡实验**

今天把 Day 6–9 学过的 GPU、CUDA、Triton 和性能分析，与 Day 10 的 Transformer、QKV 和 KV Cache 串起来。用一个真实的问答请求，追踪输入如何变成输出，再用固定长度的输入建立性能基准，供后续与 vLLM 比较。

> **阅读路线**　先读第 1–4 节，跑通一段问答。接着读第 5–7 节，手写生成循环。第 8–11 节用于手算显存。第 12–14 节安排实验和源码阅读。第 15–17 节提供学习计划与自测。附录收录完整 Python 脚本。
>
> **实验范围**　模型常驻本地 Python 进程，使用一张 NVIDIA GPU。显存表为理论估算，性能表留待实测。

## 1. 学习目标与实验模型

今天结束时，你应当能解释模型加载、每一轮生成和显存变化，并独立测出吞吐量。先带着三个问题读下去。

1. 输入 128 个 token，生成 64 个，为什么最后缓存里通常只有 191 个位置？
2. 同样是 16 位浮点数，为什么 100000 转成 FP16 会溢出，转成 BF16 还能表示近似值？
3. 显卡能放下模型，为什么增加并发后仍可能出现 CUDA OOM？

选用 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。建议基础实验使用约 8 GiB 或更多空闲显存，长上下文和大批次需按实际情况调整。

| 配置项 | 数值 |
|---|---:|
| 参数量 | 约 1.54B |
| Transformer 层数 | 28 |
| 隐藏维度 | 1536 |
| Query 头数 | 12 |
| KV 头数 | 2 |
| 每头维度 | 128 |
| 词表维度 | 151936 |
| 最大位置配置 | 32768 |
| BF16 权重 | 约 2.87 GiB |

## 2. Hugging Face 与 Transformers

Hugging Face Hub 托管模型仓库、数据集等资源。Transformers 提供分词器、各种模型的实现以及生成接口。PyTorch 负责张量运算和算子调度，实际计算由对应设备上的算子执行。

```mermaid
flowchart TD
    H["Hugging Face Hub 或本地目录"] --> T["Transformers"]
    P["Python 推理程序"] --> T
    T --> PT["PyTorch 张量运算"]
    PT --> K["CUDA Kernel"]
    K --> G["NVIDIA GPU"]
```

### 2.1 模型仓库里有什么

| 文件 | 功能 |
|---|---|
| `config.json` | 层数、隐藏维度、头数、词表大小等网络配置 |
| `model.safetensors` | 训练后的模型参数，大模型可能分片存储 |
| `tokenizer.json` | 词表及分词规则 |
| `tokenizer_config.json` | 分词器参数、特殊标记和可能的聊天模板 |
| `generation_config.json` | 默认生成参数，例如采样与停止设置 |
| `README.md` | 模型说明、使用方法及注意事项 |

例如，从配置文件中摘出五项就可以推导出很多张量的形状。

```json
{
  "hidden_size": 1536,
  "num_hidden_layers": 28,
  "num_attention_heads": 12,
  "num_key_value_heads": 2,
  "vocab_size": 151936
}
```

### 2.2 回忆昨天的 Q、K、V

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$W_Q,W_K,W_V$ 是训练得到的投影权重，推理期间由请求共享。$X$ 是当前输入在该层的隐藏状态，随请求变化。即使两个用户调用同一个模型，他们得到的 K、V 也可能不同。权重文件还保存 Embedding、MLP 和归一化等参数，输出投影可能与输入嵌入共享权重。

## 3. Transformers 模型加载与推理流程

### 3.1 检查环境

在已有 CUDA 版 PyTorch 的环境下检查设备。为方便对照源码，本笔记选用 Transformers 4.57.1。如果你已有其他项目依赖特定版本，建议在独立环境中做实验。

```bash
conda activate infraLearning
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m pip install "transformers==4.57.1" safetensors
```

首次加载需要能访问 Hugging Face 或使用完整的本地模型目录。只给进程开放分配给你的卡，例如分配到物理卡 2 时使用 `CUDA_VISIBLE_DEVICES=2 python day11_hf.py --trace`。进程内第一张可见卡的编号为 0。如果调度系统已设置可见卡，沿用它的设置。

### 3.2 最小可运行问答

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-1.5B-Instruct"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to("cuda").eval()
messages = [{"role": "user", "content": "用一句话解释 KV Cache。"}]
x = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                            return_tensors="pt", return_dict=True).to("cuda")
print(tok.decode(x.input_ids[0]))
print(x.input_ids.shape, x.input_ids.dtype)
with torch.inference_mode():
    y = model.generate(**x, max_new_tokens=64, do_sample=False, num_beams=1, use_cache=True)
print(tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True))
```

旧版 PyTorch 若不接受 `including_emulation` 参数，可直接运行配套脚本，它包含兼容处理。

### 3.3 模型加载时发生什么

- **仓库或本地目录**包含模型配置、分词规则、权重及可能的默认生成配置。第一次下载与后续读取缓存的耗时不同。加载耗时应单独记录。
- **AutoTokenizer** 按仓库配置选择分词器。模板会加入角色标记和助手回答的起始标记。打印模板后再数 token，不能只按汉字数估算。
- **AutoModelForCausalLM** 根据 config.json 里的架构信息选择模型类，构建网络并恢复训练好的参数。Causal 表示预测下一个 token 时只能看到当前位置及之前的信息。参数从权重文件中加载，通常为 safetensors。
- **dtype 和设备**决定浮点权重的表示方式及位置。示例先加载到主机再移动到 GPU，需留出主机内存。`input_ids` 是查表用的整数索引，迁移到 GPU 时保持整数。
- **eval()** 切换 Dropout 等模块的行为。**inference_mode()** 关闭梯度记录并减少额外开销。前者不负责关闭自动求导。把模型加载放在请求循环外，所有请求可共用权重。

### 3.4 分词、模板与 Embedding

把“我喜欢吃苹果”暂时拆成“我 / 喜欢 / 吃 / 苹果”四个单元，假设它们的编号是 101、235、367、891。编号只用于说明查表原理。下面的代码会打印当前模型的真实分词。

```python
text = "我喜欢吃苹果"
ids = tok.encode(text, add_special_tokens=False)
print(tok.tokenize(text))
print(ids, tok.decode(ids))
with torch.inference_mode():
    vectors = model.get_input_embeddings()(torch.tensor([ids], device="cuda"))
    print(vectors.shape)  # [1, 实际 token 数, 1536]
```

Token 是文本单元，Token ID 是整数编号，Embedding 是通过编号查出的向量。聊天模板还会加入用户、助手等角色标记。`add_generation_prompt=True` 提示模型从助手回答开始续写。用 `tok.decode(x.input_ids[0])` 可以看清模型实际收到的文本。

### 3.5 模型参数放在哪里

```mermaid
flowchart TD
    A["硬盘上的模型文件"] --> B["CPU 加载参数"]
    B --> C["GPU 常驻权重"]
    D["输入文本"] --> E["CPU 分词与套用模板"]
    E --> F["把整数 ID 搬到 GPU"]
    C --> G["执行前向计算与生成"]
    F --> G
    G --> H["将新 ID 解码为文本"]
```

`AutoModelForCausalLM` 中，Auto 表示根据配置选择模型类，Causal LM 指按因果关系预测下一个 token 的语言模型。可以用以下代码确认设备和权重形状。

```python
print(type(model).__name__, model.device, model.dtype)
for name, p in model.named_parameters():
    if "layers.0.self_attn" in name or "embed_tokens" in name:
        print(name, tuple(p.shape), p.dtype, p.device)
```

| 权重 | PyTorch 存储形状 | 原因 |
|---|---|---|
| Embedding | [151936, 1536] | 每个词表行有 1536 维 |
| Q 投影 | [1536, 1536] | 12 × 128 个输出分量 |
| K 投影 | [256, 1536] | 2 × 128 个输出分量 |
| V 投影 | [256, 1536] | 2 × 128 个输出分量 |

PyTorch 线性层按“输出维度、输入维度”存权重，计算时会使用权重的转置。GQA 让每 6 个 Query 头共用一组 K、V。

### 3.6 推理模式和输入掩码

| 接口 | 职责 |
|---|---|
| `model.train()` | 让模型进入训练状态 |
| `model.eval()` | 切换到评估状态，例如关闭 Dropout 的随机丢弃 |
| `torch.no_grad()` | 禁止记录梯度 |
| `torch.inference_mode()` | 关闭梯度记录，进一步减少部分自动求导开销 |

假设两条请求分别长 4 和 2。示例用 0 代替填充 ID，真实模型应使用自己的 pad token。

```python
input_ids = [[101, 235, 367, 891], [0, 0, 101, 235]]
attention_mask = [[1, 1, 1, 1], [0, 0, 1, 1]]
```

第二行前两个位置是填充。Padding Mask 标明有效内容，Causal Mask 限制各位置访问未来信息。对于 decoder-only 模型的批量生成，一般使用左侧填充，确保最后一列是有效输入。

## 4. 从一次 forward 到 model.generate()

`model(**x)` 执行一次前向传播。`model.generate(**x)` 负责组织多次前向传播、选取 token、维护缓存和检查停止条件。对于这里的模型，默认返回的 ID 序列包含输入前缀，所以解码回答前要按输入长度切掉前缀。

### 4.1 Logits 是什么

假设输入“中国的首都是”，词表里只有五个候选。下表是教学用的原始分数。

| 候选 | 北京 | 上海 | 广州 | 深圳 | 南京 |
|---|---:|---:|---:|---:|---:|
| Logits | 8.5 | 2.1 | 1.3 | 0.8 | 1.5 |

Softmax 将分数转换为概率，$p_i=e^{z_i}/\sum_j e^{z_j}$。贪心解码可直接挑选最大分数，结果为“北京”。实际模型的一个 token 可能只覆盖词的一部分。

```mermaid
flowchart TD
    A["输入 ID，1 × 10"] --> B["Embedding，1 × 10 × 1536"]
    B --> C["28 层 Transformer"]
    C --> D["隐藏状态，1 × 10 × 1536"]
    D --> E["LM Head 完整词表投影"]
    E --> F["分数，1 × 10 × 151936"]
    F --> G["取最后位置，1 × 151936"]
    G --> H["选出下一个 ID，1 × 1"]
```

### 4.2 为什么使用最后一个位置

输入“我 / 喜欢 / 吃 / 苹果”时，第一行分数用于预测“我”后面的 token，第二行用于预测“我喜欢”后面的 token。最后一行包含整个已知前缀的信息，适合预测新的内容。LM Head 把隐藏向量映射到词表空间，计算形式为 $HW_{vocab}^{T}$。

### 4.3 打印张量形状

以下片段接着上面的代码运行。设 B 是批大小，S 是模板处理后的输入长度。示例不含 padding。

```python
with torch.inference_mode():
    out = model(**x, use_cache=True, logits_to_keep=1)
    print(out.logits.shape)
    print(out.past_key_values.get_seq_length())
    first = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    print(first.shape, tok.decode(first[0]))
del out
```

| 数据 | 形状 | 含义 |
|---|---|---|
| input_ids | [B, S] | 每个 token 的整数编号 |
| attention_mask | [B, S] | 标明哪些位置有效，和模型内部因果约束配合 |
| embedding 后 | [B, S, 1536] | 通过查表得到每个位置的初始向量 |
| 每层 Q | [B, 12, S, 128] | 12 个查询头提出的问题 |
| 每层 K 和 V 各自 | [B, 2, S, 128] | 两组可供后续查询的信息 |
| 最后位置的 logits | [B, 1, 151936] | 只投影最后一个位置得到的候选分数 |
| first | [B, 1] | 直接按原始分数选出的一个 ID |

在这个模型里，完整投影可以得到 [B, S, 151936]。设置 `logits_to_keep=1` 节省词表投影和输出空间，前面的位置仍要参与 Prefill。直接取原始分数的最大值没有应用重复惩罚等规则，结果可能和默认生成配置不同。

## 5. 手写生成循环，观察 KV Cache

假设分词后输入为 A、B、C、D，模型依次生成 X、Y、Z。符号只表示 token ID。下面是单束、普通自回归、开启动态缓存的例子。

| 轮次 | forward 真正收到的 ID | 这一轮可查询的 K、V 对应位置 | 从最后一行分数选出 |
|---|---|---|---|
| Prefill | A B C D | A B C D | X |
| 第一次 Decode | X | A B C D X | Y |
| 第二次 Decode | Y | A B C D X Y | Z |

**为何不用把 X 送回去才能得到 X？** 在训练时，每个位置的目标是它后面的一个 token。输入 D 的最后一行输出已经用来预测 X。等到下一轮把 X 作为输入，才会产生 X 的 K、V，并用 X 的 Q 去查询全部可见位置。过去位置看不到未来，K、V 可以复用。过去的 Q 已经在其所属轮次用完。

从这张表推出三个结论。

1. 生成 N 个 token 通常需要 1 次 Prefill 和 N−1 次 Decode。得到最后一个就可以停止。
2. 生成序列长度为 S+N。最后一次 forward 结束时，普通动态缓存的有效长度通常是 S+N−1，最后选出的 token 还未参与计算。
3. 关闭缓存后，每轮输入长度分别变成 4、5、6。开启缓存时分别为 4、1、1。即使只送 1 个新 token，注意力仍需读取历史 K、V。长上下文会让单步开销增长。

### 5.1 两种版本的生成代码

接着第 3 节的模型和输入运行。示例采用单条无填充请求，固定步数，省略 EOS、重复惩罚和复杂停止条件。只投影最后一个位置，方便控制显存。

```python
@torch.inference_mode()
def simple_generate(model, input_ids, max_new_tokens):
    for _ in range(max_new_tokens):
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, token], dim=1)
    return input_ids


@torch.inference_mode()
def generate_with_cache(model, input_ids, max_new_tokens):
    past = None
    generated = input_ids
    for _ in range(max_new_tokens):
        out = model(input_ids=input_ids, past_key_values=past,
                    use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, token], dim=1)
        input_ids = token
    return generated


for fn in (simple_generate, generate_with_cache):
    result = fn(model, x.input_ids, 8)
    print(fn.__name__, tok.decode(result[0, x.input_ids.shape[1]:]))
```

开启缓存后，`generated` 保留完整答案，`input_ids` 在后续各轮只保留最新 ID。两者职责不同。若输入 1000 个 token，再生成 100 个，关闭缓存总共处理 1000 到 1099 的和，即 104950 个位置。开启缓存只需新处理 1099 个位置，但每轮还要查询历史 K、V，所以位置数的比值不能直接当作加速倍数。

### 5.2 Transformers 生成流程

```mermaid
flowchart TD
    A["读取生成配置"] --> B["准备输入和缓存"]
    B --> C["执行 forward"]
    C --> D["更新 KV、掩码与位置"]
    D --> E["处理最后位置的分数"]
    E --> F["选出并追加新 ID"]
    F --> G{"满足停止条件？"}
    G -->|"否"| B
    G -->|"是"| H["返回生成结果"]
```

## 6. Prefill 和 Decode 为什么性能不同

Prefill 一次处理整个 prompt，计算输入各层的 K、V，并预测首个输出。Decode 用最新的 token 查询历史缓存，逐步生成后续内容。单条输入长 1000、输出长 4 的示例如下。

| 阶段 | 本轮输入长度 | 更新后缓存长度 | 生成的 token |
|---|---:|---:|---|
| Prefill | 1000 | 1000 | 第 1 个 |
| Decode 1 | 1 | 1001 | 第 2 个 |
| Decode 2 | 1 | 1002 | 第 3 个 |
| Decode 3 | 1 | 1003 | 第 4 个 |

考虑同一个线性层 $Y=XW$。权重矩阵为 $1536\times1536$。Prefill 时 $X$ 为 $1000\times1536$，多个位置可以复用相同权重。在单条请求的 Decode 中，$X$ 只有 $1\times1536$，却仍需读取大量权重，计算量与数据搬运量之比下降。

| 特点 | Prefill | 小批量 Decode |
|---|---|---|
| 单条请求的输入 | 整段 prompt | 通常为 1 个 token |
| 典型矩阵运算 | 大矩阵乘法 GEMM | 接近矩阵向量乘法 GEMV |
| 权重复用 | 较高 | 较低 |
| 常见限制 | 计算吞吐 | 显存带宽 |
| 重点指标 | 首 token 延迟 | 后续 token 间隔 |
| KV 操作 | 建立缓存 | 读历史、追加新数据 |

这些是常见现象，具体瓶颈要结合输入长度、批大小、硬件和算子分析。Continuous Batching 可以让多个活跃请求在同一步共同使用模型，提高权重复用率。长上下文下，读取 KV 的开销也会增加。

## 7. 生成策略与常用参数

假设仅有三个候选，分数为 3、2、1。贪心选择最大分数对应的第一个候选，softmax 不改变大小顺序。随机采样先将这些分数变成约 66.5%、24.5%、9.0% 的概率，再抽取。实际生成会先根据参数调整分数，例如重复惩罚和屏蔽过早结束的 EOS。

| 参数 | 作用 |
|---|---|
| max_new_tokens | 限制新增长度，普通问答遇到结束标记可以提前停止 |
| min_new_tokens | 限制最少生成多少步，基准时可与上限设成同一个值 |
| do_sample=False，num_beams=1 | 普通贪心生成，减少采样带来的变量 |
| temperature、top_p、top_k | 采样时调节概率分布和候选范围 |
| use_cache | 在多轮 forward 之间复用历史 K、V |

`eos_token_id` 表示结束标记，`num_beams` 控制束搜索宽度。对于基准实验，使用单束贪心，固定新增长度，减少与性能无关的变量。做正常问答时通常只设上限，允许模型提前结束。

- **Temperature** 用 $z_i/T$ 替换原分数后再做 Softmax。采样时温度越低，概率越集中。
- **Top-K** 保留分数最高的 K 个候选，再归一化采样。
- **Top-P** 按概率从高到低累加，保留达到指定概率阈值的一组候选。

假设五个候选的概率依次是 60%、20%、10%、6%、4%。单独使用 Top-K=3 时保留前三个，单独使用 Top-P=0.8 时前两个已经达到 80%。实际应用中可以组合这些设置。

```python
with torch.inference_mode():
    sampled = model.generate(**x, max_new_tokens=64, do_sample=True,
                             temperature=0.7, top_k=50, top_p=0.9, use_cache=True)
print(tok.decode(sampled[0, x.input_ids.shape[1]:], skip_special_tokens=True))
```

## 8. FP16 和 BF16

浮点数可以类比科学计数法。指数决定数量级，尾数决定在同一数量级内可以分多细。三种格式均有 1 个符号位。

| 格式 | 指数位 | 小数位 | 每个数 | 最大有限正数 |
|---|---:|---:|---:|---:|
| FP32 | 8 | 23 | 4 B | 约 3.4×10³⁸ |
| FP16 | 5 | 10 | 2 B | 65504 |
| BF16 | 8 | 7 | 2 B | 约 3.39×10³⁸ |

在 1 附近，FP16 向上的间隔是 1/1024，BF16 为 1/128。输入 1.001，FP16 能保留更多细节。输入 100000，FP16 会溢出，BF16 仍能表示近似值。用下面的代码亲自观察。

```python
import torch
v = torch.tensor([1.001, 100000.0])
for dtype in [torch.float16, torch.bfloat16]:
    print(dtype, v.to(dtype).float().tolist())
```

两种 16 位格式的理论权重显存相同。支持原生 BF16 时优先尝试 BF16，若使用 FP16，要检查是否出现非有限值或文本质量异常。具体速度与硬件、算子和输入有关。部分归一化或累加可在更高精度执行，权重类型不能代表每一个操作的类型。

| 输入 | 转 FP16 再转回 FP32 | 转 BF16 再转回 FP32 |
|---|---:|---:|
| 1.001 | 1.0009765625 | 1.0 |
| 100000 | inf | 99840 |

FP16 的 10 位小数能保留更多有效数字，BF16 的 8 位指数使它拥有接近 FP32 的动态范围。浮点数上溢会产生无穷大，后续运算可能出现 NaN。支持相应数据类型的 GPU 可以使用 Tensor Core 加速部分矩阵运算。

```python
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability())
print(torch.cuda.is_bf16_supported(including_emulation=False))
```

## 9. 模型权重显存

$$
M_{weights}=P\times w
$$

参数量乘每个参数的字节数。模型标称约 1.54B 个参数，16 位约 3.08 GB，即 2.87 GiB。1 GB 等于 10⁹ 字节，1 GiB 等于 2³⁰ 字节。单进程单副本扩大 batch 通常共享这些参数。用代码统计可避开模型名称的四舍五入。

```python
print(sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3)
```

$P$ 是参数个数，$w$ 是每个参数的字节数。PyTorch 中 `p.numel()` 给出元素总数，`p.element_size()` 给出每个元素的字节数。也可以用 `sum(p.numel() for p in model.parameters()) / 1e9` 查看实际的十亿参数数目。

### 9.1 权重速查表

下表统一用十进制 GB，按所有参数均采用对应位宽估算。INT8 和 INT4 还要考虑量化元数据、缩放因子和保留高精度的部分。

| 参数量 | FP32 | FP16 / BF16 | INT8 | INT4 |
|---|---:|---:|---:|---:|
| 1.5B | 6 | 3 | 1.5 | 0.75 |
| 3B | 12 | 6 | 3 | 1.5 |
| 7B | 28 | 14 | 7 | 3.5 |
| 8B | 32 | 16 | 8 | 4 |
| 14B | 56 | 28 | 14 | 7 |
| 32B | 128 | 64 | 32 | 16 |
| 70B | 280 | 140 | 70 | 35 |

以 7B 的 BF16 权重为例，$7\times10^9\times2=14\times10^9$ 字节，约为 13.04 GiB。估算显卡能否承担任务时，还需计算请求缓存和执行过程中的峰值。

## 10. KV Cache 显存

### 10.1 从一个 token 推到整个批次

假设是 BF16 缓存，每一层的 K、V 都单独保存。

| 推导步骤 | 计算 | 数据量 |
|---|---|---:|
| 单层、一个头、一个 token 的 K | 128 × 2 | 256 B |
| 加上同位置的 V | 256 × 2 | 512 B |
| 加上全部 2 个 KV 头 | 512 × 2 | 1024 B |
| 覆盖全部 28 层 | 1024 × 28 | 28672 B |
| 再考虑 B 条请求、每条 T 个缓存位置 | 28672 × B × T | 28 × B × T KiB |

$$
M_{KV}=2\times L\times B\times T\times H_{kv}\times D\times w
$$

每层的 K 和 V 各是 [B, Hkv, T, D]。设层数为 L，每个元素 w 字节。等长请求、完整注意力、未量化且无共享前缀时，将 K 和 V 的元素总数乘以每个元素的字节数即可得到有效数据量。

2 表示 K 和 V 两份。这个模型一层有 12 个 Q 头和 2 个 KV 头，属于 GQA，每 6 个 Q 头共享一组 K/V。每头维度为 1536 ÷ 12 = 128。单条请求每多缓存一个 token，就会多存

**2 × 28 × 2 × 128 × 2 = 28672 B = 28 KiB**。

| 同时处理的序列数 | 每条有效缓存长度 | 总 KV 数据量 |
|---:|---:|---:|
| 1 | 128 | 3.5 MiB |
| 1 | 1024 | 28 MiB |
| 1 | 4096 | 112 MiB |
| 8 | 4096 | 896 MiB |
| 32 | 4096 | 3.5 GiB |

最后一行中，缓存已经超过模型权重。这就是高并发服务需要管理 KV 空间的原因。对于不等长请求，紧凑存储可把 B×T 换成各条有效长度之和。普通填充批次、静态预分配、分块取整和前缀共享都会改变实际分配量。

### 10.2 上下文和并发怎样改变缓存大小

| 每条缓存长度 | 单条请求的 KV | 每条均为 4096 时的批大小 | 对应批次的总 KV |
|---:|---:|---:|---:|
| 128 | 3.5 MiB | 1 | 112 MiB |
| 512 | 14 MiB | 2 | 224 MiB |
| 1024 | 28 MiB | 4 | 448 MiB |
| 2048 | 56 MiB | 8 | 896 MiB |
| 4096 | 112 MiB | 16 | 1.75 GiB |
| 8192 | 224 MiB | 32 | 3.5 GiB |
| 16384 | 448 MiB | 64 | 7 GiB |
| 32768 | 896 MiB | 128 | 14 GiB |

表的左右两部分是两组独立实验。左边固定单条请求，右边固定每条的缓存长度。在同一个模型副本下，权重仍约为 2.87 GiB。开启服务后，请求随时进入和结束，缓存所需空间会动态变化。后面学习 vLLM 的 PagedAttention、分块管理、前缀缓存和连续批处理时，可以回到这张表估算容量。

### 10.3 为什么 GQA 可以节省空间

假设 Query 头数、网络层数和每头维度都保持一致，只改变 KV 头数。

| 注意力结构 | Q 头数 | KV 头数 | 单 token 全部层的 KV |
|---|---:|---:|---:|
| MHA | 12 | 12 | 168 KiB |
| GQA | 12 | 2 | 28 KiB |
| MQA | 12 | 1 | 14 KiB |

**代入公式时要看 `num_key_value_heads`。** 如果误将 12 个 Q 头当成 KV 头，本例的估算结果会放大 6 倍。

## 11. 为什么模型能加载，推理时却 OOM

推理时还有激活、临时算子工作区、logits 和缓存扩容产生的短期内存。PyTorch 的 allocated 表示张量当前占用，reserved 表示分配器管理的总量，包含 allocated。两者不应相加。nvidia-smi 还能看见 CUDA 上下文和部分由其他库分配的显存。函数返回后，若不保留缓存引用，缓存可以被释放，所以计时后只读当前值容易漏掉峰值。

| 显存来源 | 何时使用 |
|---|---|
| 权重 | 加载后通常常驻 |
| KV Cache | 缓存已处理的位置，请求变长时增长 |
| 中间激活 | Attention、MLP 等计算期间 |
| 临时工作区 | 依算子实现和输入形状而变化 |
| Logits | 词表投影与选 token 期间 |
| CUDA 上下文 | GPU 运行时自身的开销 |

```python
print("当前张量 GiB", torch.cuda.memory_allocated() / 1024**3)
print("分配器保留 GiB", torch.cuda.memory_reserved() / 1024**3)
print("张量峰值 GiB", torch.cuda.max_memory_allocated() / 1024**3)
```

例如当前张量占 4 GiB，分配器保留 6 GiB，差出的约 2 GiB 是分配器尚未用于活跃张量的部分。可以联系 Day 2 的内存池理解缓存复用。`torch.cuda.empty_cache()` 只能将可以归还的空闲显存交回，仍被张量引用的部分会继续占用。测量前用 `torch.cuda.reset_peak_memory_stats()` 重置峰值统计。

## 12. 建立推理 Benchmark

### 12.1 四个核心指标

| 指标 | 含义 | 示例 |
|---|---|---|
| TTFT | 从约定的请求起点到首 token 可用 | 第一个 token 在 0.5 秒时出现 |
| TPOT | 首 token 之后的平均每 token 耗时 | 101 个 token，首末间隔 2 秒，平均 20 ms |
| Throughput | 全部请求的输出 token 数除以总耗时 | 10 秒生成 1000 个，吞吐量为 100 token/s |
| E2E Latency | 从请求发起到完成的总时间 | 最后一个 token 在 2.5 秒时到达，忽略后处理则为 2.5 秒 |

同一请求、相同起点和终点，以最后一个 token 到达为完成时刻，若 $N>1$，则

$$
\mathrm{TPOT}=\frac{t_{last}-t_{first}}{N-1},\qquad
\mathrm{E2E}=\mathrm{TTFT}+(N-1)\mathrm{TPOT}
$$

### 12.2 为什么要同步和预热

CUDA 默认异步执行。计时前同步，排除之前尚未完成的工作。计时结束前再次同步，确保本次任务已执行完。首次运行可能包含运行时初始化、显存分配、算子选择等额外耗时。正式测试前，先使用相同形状预热，再重复测量。

```python
import time
import statistics

@torch.inference_mode()
def run_once():
    return model.generate(**x, min_new_tokens=64, max_new_tokens=64,
                          do_sample=False, num_beams=1, use_cache=True)

for _ in range(2):
    run_once()

times = []
for _ in range(5):
    torch.cuda.synchronize()
    start = time.perf_counter()
    answer = run_once()
    torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
    count = answer.shape[0] * (answer.shape[1] - x.input_ids.shape[1])
    del answer
seconds = statistics.median(times)
print("中位耗时 s", seconds, "总输出 token/s", count / seconds)
```

固定输出长度时可用批大小乘新增长度计算总 token 数。如果不同请求在不同时间结束，应按真实生成长度统计，避免计入结束后的 padding。

## 13. 六个单卡实验与记录表

将附录中的代码另存为 `day11_hf.py`。已有该脚本时可以直接运行。默认每条合成输入 128 个 token，输出 64 个。

| 实验 | 操作 | 重点观察 |
|---|---|---|
| 1 | 使用 `--trace` | 真实对话的前四次 forward，假设输入长 20，预期为 20、1、1、1 |
| 2 | 加入 `--no-cache` | 同一输入变成 20、21、22、23，比较耗时和峰值 |
| 3 | 改输入长度 | 128、512、1024、4096，记录输入变长的影响 |
| 4 | 改批大小 | 1、4、8、16，区分每条延迟和总吞吐量 |
| 5 | 改权重类型 | 在支持的 GPU 上分别测 FP16 和 BF16 |
| 6 | 保存结果 | 记录版本、GPU、模型配置、时延、吞吐和峰值 |

配套脚本先可选地用正常问题追踪四轮，再用相同的普通 token 构造精确长度的输入。追踪钩子会在计时前移除。合成输入用于测性能，不评估问答质量。未执行的 GPU 数据请自己填入表中。

```bash
# 无依赖估算，默认模型，8 条请求各缓存 4096 个 token
python day11_hf.py --estimate-only --batch 8 --prompt-tokens 4096 --new 1

# 首先比较两次 trace 的 input 和 cached_tokens
python day11_hf.py --trace
python day11_hf.py --trace --no-cache

# 分别改变输入长度和批大小
python day11_hf.py --prompt-tokens 512
python day11_hf.py --prompt-tokens 4096
python day11_hf.py --batch 4
python day11_hf.py --batch 8
python day11_hf.py --batch 16
python day11_hf.py --prompt-tokens 1024
python day11_hf.py --prompt-tokens 1024 --batch 4

# 只改精度，原生支持 BF16 的设备上进行
python day11_hf.py --dtype bf16
python day11_hf.py --dtype fp16

# 单步调用，可作为本地首 token 耗时的近似
python day11_hf.py --prompt-tokens 1024 --new 1
```

默认每组预热 2 次，正式测 5 次取中位数。同步后开始计时，生成完成并再次同步后停止计时。含 Python 生成逻辑、Prefill、选 token 和 Decode，排除下载、加载、分词、输入搬运、输出转文本及网络。记录 GPU、驱动版本、框架版本、模型版本、注意力后端和其他任务是否占用 GPU。

| 组 | B | S | N | KV | dtype | 中位耗时 ms | 输出 token/s | 张量峰值 MiB |
|---|---:|---:|---:|---|---|---:|---:|---:|
| A | 1 | 128 | 64 | 开 | 自动 | | | |
| B | 1 | 128 | 64 | 关 | 自动 | | | |
| C | 1 | 1024 | 64 | 开 | 自动 | | | |
| D | 4 | 1024 | 64 | 开 | 自动 | | | |
| E | 1 | 128 | 64 | 开 | BF16 | | | |
| F | 1 | 128 | 64 | 开 | FP16 | | | |
| G | 1 | 1024 | 1 | 开 | 自动 | | | |
| H | 1 | 512 | 64 | 开 | 自动 | | | |
| I | 1 | 4096 | 64 | 开 | 自动 | | | |
| J | 4 | 128 | 64 | 开 | 自动 | | | |
| K | 8 | 128 | 64 | 开 | 自动 | | | |
| L | 16 | 128 | 64 | 开 | 自动 | | | |

- **吞吐量**为 B×N 除以整次调用秒数。D 组一次有 256 个新 token。吞吐提升不一定意味着单条请求更快。
- **TTFT** 是从约定的起点到首个 token 可用的时间。G 近似本地首 token 开销，包含生成准备和返回开销。在线 TTFT 还可能包含网络、排队、分词和流式传输。
- **TPOT** 关注首 token 之后每个新 token 平均耗时。同一条请求中可用末 token 与首 token 时间差除以 N−1。用 C 和 G 两次调用的中位耗时差除以 63，只能粗估。N=1 时无 TPOT。
- **extra_peak_MiB** 是张量峰值减去测试前张量占用，包含临时分配。不能把它直接当作 KV Cache 大小。A 组最后缓存 191 个位置，理论数据量约 5.22 MiB。
- **后续与 vLLM 对比**时统一 GPU、模型版本、精度、有效输入输出长度、并发方式、采样规则和计时边界。静态批处理与在线并发请求应分开记录。

## 14. 源码阅读任务

先读 [Transformers 4.57.1 的 generation/utils.py](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L2559-L2624)。定位 `GenerationMixin.generate` 后跳到 `_sample`，这个版本的普通贪心也经过它。顺着循环找以下操作。

1. `prepare_inputs_for_generation` 根据已有缓存和位置等信息准备本轮输入。注意区分外层保存的完整 ID 与本轮送进网络的 ID。
2. `self(**model_inputs)` 或 `model_forward(...)` 做前向计算。
3. `_update_model_kwargs_for_generation` 将缓存、mask 和位置等信息传向下一步。
4. `outputs.logits[:, -1, :]` 取最后一行，`logits_processor` 根据约束调整分数。
5. `argmax` 或 `multinomial` 选择新 ID，`torch.cat` 拼接结果，检查停止条件。

再看 [modeling_qwen2.py](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py)，搜索 `Qwen2ForCausalLM`、`lm_head`、`Qwen2Attention` 和 `past_key_values.update`，找出把隐藏状态变成分数、把本轮 K/V 加入缓存的两处代码。

最后打开 [cache_utils.py](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py)，搜索 `DynamicCache`、`DynamicLayer` 和 `update`。用第 13 节观察到的长度检查缓存在哪个维度增长。阅读时，试着把代码中的语句和第 5 节的手写循环逐行对应。

## 15. 今天的学习安排

| 时间 | 内容 | 验收结果 |
|---|---|---|
| 40 分钟 | 加载模型和分词器 | 跑通一次问答 |
| 60 分钟 | 生成循环、Prefill、Decode | 手写两个版本的 greedy 生成 |
| 30 分钟 | FP16、BF16 | 能解释两组数字的舍入与溢出 |
| 40 分钟 | 权重与 KV Cache | 独立推导 28 KiB/token |
| 90 分钟 | Benchmark 实验 | 留下可比较的性能表格 |
| 40 分钟 | 阅读 Transformers 源码 | 找到前向、缓存更新和选 token 的代码 |
| 20 分钟 | 复习 | 独立完成下方计算题 |
| **5 小时 20 分钟** | **合计** | **获得单卡 Transformers 推理基准** |

## 16. 面试自测题

### 16.1 基础题

1. `model()` 和 `model.generate()` 有什么区别？
2. `model.eval()` 能否关闭梯度记录？它与 `torch.no_grad()` 的作用有何不同？
3. Logits 是什么？贪心选取时为何可以跳过 Softmax？
4. 为什么生成时要取 `logits[:, -1, :]`？
5. FP16 和 BF16 的指数位和小数位各是多少？

### 16.2 进阶题

6. 为什么较长的 Prefill 常更容易受到计算吞吐的限制？
7. 为什么小批量 Decode 常受显存带宽限制？
8. 历史 K、V 可以复用，为什么无需保留历史 Q？
9. GQA 怎样节省 KV Cache？
10. 提高批大小为何可能提高吞吐量，同时增加单次调用耗时？
11. 模型已经加载成功，推理为什么仍可能 OOM？

### 16.3 显存计算题

一款 7B 模型有 32 层、32 个 Q 头、8 个 KV 头，每头维度 128。权重与缓存都采用 BF16。8 条请求各缓存 4096 个位置。估算权重、单 token 缓存、总缓存以及两者合计的数据量。

**参考答案**

1. 权重约 $7\times10^9\times2$ 字节，即 14 GB，约 13.04 GiB。
2. 单 token 的 KV 为 $2\times32\times8\times128\times2=131072$ 字节，即 128 KiB。
3. 8 条请求合计 $128\times4096\times8$ KiB，即 4 GiB。
4. 合计约 17.04 GiB，此外还要预留激活、临时工作区和运行时开销。

### 16.4 用实验检验理解

1. 输入 128 个 token，生成 64 个，开启动态缓存后 forward 收到多少个位置？第一次 128 个，之后 63 次各 1 个，总共 191 个。关闭缓存则是 128 到 191 的和，共 10208 个。这个比例不能直接当成加速倍数。
2. 提高 batch 为何可能提高吞吐？同一批多个 token 能复用权重读取，更容易让 GPU 忙起来。显存、访存带宽与排队延迟会限制收益。
3. 为什么缓存开启后显存峰值可能比关闭时更低？关闭后每轮重新计算更长序列，中间张量可能更大，具体取决于后端。
4. 假设一个同层数、同头维度的模型把 KV 头换成 12 个，每 token 缓存是多少？28 KiB × 6 = 168 KiB。

## 17. 今日复习便利贴

| 概念 | 一句话记忆 |
|---|---|
| Tokenizer | 把文本转换为整数 ID |
| Embedding | 用 ID 查表得到向量 |
| Logits | 模型给候选 token 的原始分数 |
| Forward | 执行一次模型前向计算 |
| Generate | 反复前向、选择 token、更新缓存和检查停止条件 |
| Prefill | 处理输入，建立缓存，得到首个输出 |
| Decode | 用最新 token 查询历史 K、V，继续生成 |
| FP16 | 2 字节，在同一数量级内保留更多精度 |
| BF16 | 2 字节，动态范围更大 |
| 权重 | 相同模型副本的不同请求可以共享 |
| KV Cache | 历史 token 在各层的键和值 |
| TTFT | 首 token 延迟 |
| TPOT | 首 token 后的平均每 token 耗时 |
| Throughput | 每秒生成的新 token 总数 |
| Baseline | 比较后续优化效果的基准 |

**三个核心公式**

$$
M_{weights}=P\times w_{weights}
$$

$$
M_{KV}=2\times L\times B\times T\times H_{kv}\times D\times w_{KV}
$$

$$
\mathrm{Throughput}=\frac{\sum_i N_i}{\Delta t}
$$

权重和缓存可以使用不同的数据类型。$N_i$ 为每条请求实际生成的 token 数，$\Delta t$ 为整组请求的测量时长，单位为秒。

## 参考资料

- [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 与 [模型配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
- [Transformers 模型加载](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model)、[聊天模板](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)、[生成参数](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation)、[缓存原理](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)
- [PyTorch CUDA 计时及内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html) 与 [NVIDIA 浮点精度说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html)

## 附录｜完整单卡基准脚本

将下面整个 Python 代码块保存为 `day11_hf.py`，按照第 13 节的命令运行。`--estimate-only` 模式仅依赖 Python 标准库。语法和显存估算已检查，GPU 推理需要在实际 CUDA 设备上验证。

```python
"""Day 11 | Qwen2.5-1.5B-Instruct 单卡推理。建议 Transformers 4.57.1。
python day11_hf.py --trace
python day11_hf.py --prompt-tokens 512 --batch 1 --new 64
python day11_hf.py --estimate-only --prompt-tokens 4096 --new 1 --batch 8
"""
import argparse
import statistics
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MIB = 1024 ** 2


def kv_bytes(batch, length, layers=28, heads=2, head_dim=128, width=2):
    # 仅计算所有层未压缩 K 和 V 的有效数据，不含临时张量。
    return 2 * layers * batch * heads * length * head_dim * width


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="同款模型的仓库名或本地路径")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    p.add_argument("--trace", action="store_true", help="先观察真实对话的前四步，再计时")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt-tokens", type=int, default=128, help="性能测试的合成输入长度")
    p.add_argument("--new", type=int, default=64)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--estimate-only", action="store_true", help="按默认模型结构估算，无需安装依赖")
    args = p.parse_args()
    if min(args.batch, args.prompt_tokens, args.new, args.repeats) < 1:
        p.error("batch、prompt-tokens、new 和 repeats 都必须为正整数")
    if args.prompt_tokens + args.new > 32768:
        p.error("本实验将输入加输出限制在 32768 个 token 以内")
    return args


def main():
    a = arguments()
    b, s, n = a.batch, a.prompt_tokens, a.new
    cache = not a.no_cache
    if a.estimate_only:
        amount = kv_bytes(b, s+n-1) if cache else 0
        print(f"{MODEL} | 16-bit weights ≈ {1.54e9*2/1024**3:.2f} GiB")
        print(f"final KV payload = {amount/MIB:.4f} MiB (B={b}, S={s}, N={n}, cache={cache})")
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available():
        raise SystemExit("请在可用的 NVIDIA GPU 和 CUDA 版 PyTorch 环境中运行，或使用 --estimate-only")
    device = "cuda:0"
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    if a.dtype == "bf16" and not native_bf16:
        raise SystemExit("未检测到原生 BF16 支持，请使用 --dtype fp16")
    dtype = torch.bfloat16 if a.dtype == "bf16" or (a.dtype == "auto" and native_bf16) else torch.float16
    print(f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} "
          f"CUDA={torch.version.cuda} transformers={transformers.__version__}")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device).eval()
    c = model.config
    width = next(model.parameters()).element_size()
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    payload = kv_bytes(b, s+n-1, c.num_hidden_layers, c.num_key_value_heads, head_dim, width)
    weight = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"model={a.model} revision={getattr(c, '_commit_hash', None)} dtype={model.dtype} "
          f"attention={getattr(c, '_attn_implementation', None)}")
    print(f"parameter bytes={weight:,} ({weight/1024**3:.3f} GiB)")
    print(f"B={b} S={s} N={n} cache={cache} final KV estimate={(payload if cache else 0)/MIB:.4f} MiB")

    def settings(count):
        # 显式创建配置，避免继承仓库中默认的采样和重复惩罚。
        return GenerationConfig(
            do_sample=False, num_beams=1, min_new_tokens=count, max_new_tokens=count,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tok.pad_token_id, use_cache=cache,
        )

    @torch.inference_mode()
    def trace():
        messages = [{"role": "user", "content": "中国的首都是哪里？请简短回答。"}]
        inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt").to(device)
        print("对话模板（含特殊标记）", tok.decode(inputs.input_ids[0]))
        print("对话输入长度", inputs.input_ids.shape[1])
        lengths = []

        def observe(module, args, kwargs, out):
            ids = kwargs.get("input_ids")
            if ids is None:
                ids = args[0]
            lengths.append(ids.shape[1])
            past = out.past_key_values
            length = past.get_seq_length() if past is not None else 0
            print(f"step={len(lengths)} input={tuple(ids.shape)} "
                  f"logits={tuple(out.logits.shape)} cached_tokens={length}")

        handle = model.register_forward_hook(observe, with_kwargs=True)
        try:
            answer = model.generate(**inputs, generation_config=settings(4))
        finally:
            handle.remove()
        new_ids = answer[0, inputs.input_ids.shape[1]:].tolist()
        print("前四个新 token", new_ids, tok.decode(new_ids, skip_special_tokens=False))
        print("逐轮送入模型的长度", lengths)

    @torch.inference_mode()
    def bench():
        # 用同一个普通 token 构造精确长度、无 padding 的负载。文本质量不在测试范围内。
        token = tok.encode("你", add_special_tokens=False)[0]
        ids = torch.full((b, s), token, device=device, dtype=torch.long)
        mask = torch.ones_like(ids)
        config = settings(n)

        def run():
            return model.generate(input_ids=ids, attention_mask=mask, generation_config=config)

        for _ in range(2):
            run()
        torch.cuda.synchronize()
        durations, peaks = [], []
        base = torch.cuda.memory_allocated()
        for _ in range(a.repeats):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = run()
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            peaks.append(torch.cuda.max_memory_allocated())
            if result.shape != (b, s+n):
                raise RuntimeError(f"输出长度与预期不同 {tuple(result.shape)}")
            del result
        median = statistics.median(durations)
        print("times_ms =", [round(t*1000, 2) for t in durations])
        print(f"median_generate_ms={median*1000:.2f} output_tokens_per_s={b*n/median:.2f}")
        print(f"base_allocated_MiB={base/MIB:.2f} peak_allocated_MiB={max(peaks)/MIB:.2f} "
              f"extra_peak_MiB={(max(peaks)-base)/MIB:.2f} "
              f"reserved_end_MiB={torch.cuda.memory_reserved()/MIB:.2f}")

    if a.trace:
        trace()
    bench()


if __name__ == "__main__":
    main()
```
