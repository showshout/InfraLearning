# Day 12 ｜ 从 model.generate() 到 vLLM 推理服务

**主线问题**　你已经能在一张 GPU 上生成回答。如果第二个同学在第一个回答还没生成完时发来问题，谁决定什么时候开始处理他的问题？两个人的 KV Cache 怎么放？他们各自如何收到答案？

建议用 4～5 小时完成这份实验。示例使用 Linux 单张 NVIDIA GPU、Qwen2.5-1.5B-Instruct 和同一台机器上的两个终端。附录包含完整实验脚本。把附录代码保存为 `day12_vllm.py`，在脚本所在目录运行各节命令。表中的时序与概率都是教学示例，实测数据请填在最后的记录表里。

## 学习目标

- [ ] 能解释从用户提交消息到客户端收到第一段文字的过程。
- [ ] 能分别使用 `LLM.chat()` 和 `vllm serve` 完成离线与在线推理。
- [ ] 能读取生成长度、停止原因和流式片段，区分 TTFT、TPOT 与端到端延迟。
- [ ] 能用同一组概率解释温度、Top-K 和 Top-P，独立完成参数对照实验。

**阅读顺序**　先读第 1 节，理解调度和显存管理。第 2～5 节按顺序上机。第 6 节用于填写数据和排错，第 7～8 节用于面试复习。只想快速复习时，可以直接翻到第 8 节。

## 1. 从单次生成到多请求调度（35 分钟）

在 Day 11，你可能写过类似代码。

```python
ids = model.generate(**inputs, do_sample=False, max_new_tokens=128)
new_ids = ids[:, inputs["input_ids"].shape[1]:]
answer = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
```

这里假设是常见的 decoder-only 模型，generate 返回包含输入前缀的序列。你在调用前准备好输入，调用后取出新生成的部分。换成 vLLM 后，底层仍然要计算 Attention、维护 KV Cache、得到 logits 并选择下一个 token。多出来的工作是管理许多长度不同、到达时间不同的请求。

| 层次 | 代表对象 | 负责什么 |
|---|---|---|
| 模型 | Qwen 权重与模型结构 | 给定上下文，计算下一 token 的分数 |
| 推理引擎 | vLLM | 组织执行、调度请求、分配 KV Cache、采样 |
| 服务接口 | vLLM 的 HTTP API | 收发请求和结果，支持流式传输 |
| 客户端 | curl、OpenAI Python SDK | 提交问题、读取并展示结果 |

### PyTorch、Transformers 和 vLLM 如何分工

| 工具 | 今天重点关注的功能 | 对应操作 |
|---|---|---|
| PyTorch | 张量运算、设备和数据类型 | 在 GPU 上运行矩阵乘法、使用 FP16 |
| Transformers | 模型与分词器接口、文本生成 | 加载模型、应用聊天模板、调用 `model.generate()` |
| vLLM | 组织多个请求共享推理资源 | 调度批次、管理 KV Cache、提供 HTTP 服务 |

**用一句话理解 vLLM**　模型决定如何根据上下文预测下一 token，vLLM 决定多个请求如何共享模型、GPU 时间和缓存空间。

### 1.1 一条请求经过了什么

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as API Server
    participant E as Engine Core
    participant W as GPU Worker
    C->>A: 提交 messages
    A->>E: 模板处理和分词后提交请求
    E->>E: 选择请求并分配缓存块
    E->>W: 执行 Prefill
    W-->>E: 首个生成结果
    E-->>A: 传回结果
    A-->>C: 发送可显示的正文片段
    loop 直到满足停止条件
        E->>W: 调度下一轮 Decode
        W-->>E: 新生成结果
        E-->>A: 传回结果
        A-->>C: 发送新增文本
    end
    E->>E: 释放该请求占用的资源
    A-->>C: 结束原因和可选用量统计
```

图中采用常规自回归生成和流式响应，省略了队列、异步重叠和网络缓冲。

以「用两句话解释 KV Cache」为例。

1. 客户端提交一组带角色的消息 `messages`。API Server 根据模型的聊天模板插入角色标记，分词得到 token ID。模板标记也占输入长度。
2. Engine Core 收到请求，调度器根据本轮 token 预算、空闲 KV 块和其他请求决定它何时执行。
3. GPU Worker 执行 **Prefill**。计算提示词各位置的 K、V，最后位置的 logits 可用于选出第一个新 token。长提示词有时会被分段处理。
4. 后续 **Decode** 迭代通常每次用上一步得到的 token 和历史缓存，计算新的 K、V，再预测下一个 token。历史 K、V 仍要被读取。
5. 生成结果返回前端，解码成文本。开启流式时，前端可以先发已有片段。达到停止条件后，请求结束，它占用的缓存块可以重新分配，部分前缀也可能保留供复用。

这三个组件是 vLLM V1 的典型职责划分。实际进程布局随部署配置变化。回顾 Day 3 的进程与队列时，可把「收到 HTTP 请求」和「轮到 GPU 执行」看成两个时间点，两者之间可能有排队。

### 1.2 Continuous Batching 为什么有用

假设同时只能容纳两条活跃序列，A、B 已经进入执行，A 还需 2 步，B 还需 5 步。C 在第 2 步结束时到达。为了看清调度，暂时忽略 Prefill 耗时和其他资源限制。

| 迭代 | 固定批次，整批结束才换人 | 连续批处理，允许每轮调整 |
|---|---|---|
| 1 | A、B | A、B |
| 2 | A 完成、B | A 完成、B |
| 3 | B | B、C 开始处理 |
| 4～5 | B | B 和尚未完成的 C |
| 6 | C 最早在此时开始 | 按剩余请求继续调度 |

关键是 **C 不必等 B 完成**。真实系统还要安排 C 的 Prefill，所以不能推断 C 一定在第 3 步就能显示正文。连续批处理通常能改善高并发吞吐，单个请求的延迟仍受排队、输入长度、批大小和硬件影响。不要据此断言任何场景都比 Transformers 快。

### 1.3 PagedAttention 和 KV Cache 块

假设一个物理块装 4 个 token 的 KV。某条请求已经缓存了 9 个 token，则至少要 3 个块。下表中的物理块号是假设值。

| 逻辑块 | token 位置（从 0 开始） | GPU 缓存池中的物理块 |
|---|---|---|
| 0 | 0～3 | 7 |
| 1 | 4～7 | 2 |
| 2 | 8，另有 3 个空位 | 19 |

访问第 6 个 token，即位置 5，逻辑块号是 `5 // 4 = 1`，块内偏移为 `5 % 4 = 1`。查表得到物理块 2，读偏移 1。三个块无需相邻。写入位置 9～11 可继续使用块 19，位置 12 才需要第 4 个块。

这和 Day 4 的页表映射思路相似。这里由引擎和注意力后端管理 KV 数据，KV Block 是存储单位，Day 7 的 CUDA Thread Block 是执行单位。分页改善空间利用率，模型为每个 token 存储的 K、V 元素数仍由模型结构决定。

引擎可在启动时为许多请求准备一个较大的显存池，运行时再把池里的块按需分给请求。**请求完成后空闲块增加，nvidia-smi 上的显存占用可能保持不变。**

## 2. 离线推理（50 分钟）

Offline Inference 指脚本直接持有引擎，提交一批数据并收集答案。第一次按模型名运行时可能需要联网下载权重。Online Serving 指长期运行服务，多个客户端随时发请求。两者都可以在实验室内网运行，也都能利用批处理。

| 对比项 | Offline Inference | Online Serving |
|---|---|---|
| 调用入口 | 脚本中的 `LLM` 对象 | 客户端向长期运行的服务发送 HTTP 请求 |
| 输入来源 | 通常预先准备好一批数据 | 不同客户端随时发来的请求 |
| 典型应用 | 模型评测、批量标注、数据生成 | 聊天应用、共享推理平台 |
| 重点指标 | 完成整批任务的时间、总吞吐量 | 首段等待、生成速度、并发吞吐和尾延迟 |

### 环境准备

已经有可用 vLLM 环境时直接检查版本。新装时建议保留之前做 CUDA 和 PyTorch 实验的环境，单独创建环境，避免二进制依赖冲突。下面的 0 号卡仅作演示，使用实验室分配给你的 GPU。集群已设置 CUDA_VISIBLE_DEVICES 时保留原设置。

```bash
nvidia-smi
conda create -n day12-vllm python=3.11 -y
conda activate day12-vllm
python -m pip install -U uv
uv pip install --python "$(which python)" vllm openai --torch-backend=auto
python -c 'import torch, vllm, openai; print(vllm.__version__, torch.__version__, torch.version.cuda, openai.__version__); print(torch.cuda.is_available())'
```

安装命令要求能访问软件源。不同发行版对驱动和 GPU 架构有要求，安装前对照文末 GPU 安装页。若最后输出 False，先检查 GPU 分配、驱动和环境。确认实验 GPU 可用后运行脚本，若已设置可见设备，省略行首的设备变量。

```bash
CUDA_VISIBLE_DEVICES=0 python day12_vllm.py offline
```

服务器不能下载权重时可用 `--model /实际路径/模型目录`，目录内应包含权重、配置和 tokenizer 文件。在线启动时也要改成相同目录，保留模型别名。

### 读懂核心代码

```python
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half",
              max_model_len=2048, gpu_memory_utilization=0.70,
              generation_config="vllm")
    batch = [
        [{"role": "user", "content": "用两句话解释为什么大模型推理需要 KV Cache。"}],
        [{"role": "user", "content": "用一句话解释什么是 Prefill。"}],
    ]
    params = SamplingParams(temperature=0, max_tokens=128)
    results = llm.chat(batch, params)
    for result in results:
        candidate = result.outputs[0]
        print(candidate.text, len(candidate.token_ids), candidate.finish_reason)

if __name__ == "__main__":
    main()
```

- `LLM(...)` 初始化引擎、加载模型并准备缓存。把它放在请求循环外。
- 外层列表是两条独立请求，内层列表是同一次对话的历史消息。若想追问，把之前的用户问题、助手回复和新问题按顺序放进同一个内层列表。
- `results[1].outputs[0]` 是第二条请求的第一份候选回答。离线采样参数 `n` 控制每条请求返回几份候选。两条请求各采样三份就有六份回答。
- `llm.chat()` 帮你套聊天模板。`llm.generate(["..."], params)` 接收已准备好的普通提示词，不会自动替聊天模型拼角色标记。已经手动套模板的字符串应避免再次套模板。
- `candidate.text` 已经是生成部分，不需要再按 prompt 长度截取。

### 换成普通文本续写

下面两行可放入前面示例的 `main()` 内，复用已经初始化的引擎。对指令模型做问答时优先用前面的 `chat()`。

```python
results = llm.generate(["人工智能的一个典型应用是"], params)
print(results[0].outputs[0].text)
```

**检查点**　能看到两条独立回答、各自输出长度和结束原因。离线脚本退出后，再在同一张卡上启动服务。若使用 Notebook，需要先释放之前的模型和引擎，必要时重启内核。

## 3. 把模型变成 HTTP 服务（50 分钟）

### 终端 A，启动并保持运行

```bash
conda activate day12-vllm
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name day12 \
  --host 127.0.0.1 --port 8000 \
  --dtype half --max-model-len 2048 \
  --gpu-memory-utilization 0.70 \
  --generation-config vllm
```

| 选项 | 读法及实验意义 |
|---|---|
| `--served-model-name day12` | 客户端用 day12 请求此模型，将对外名称与本地路径分开 |
| `--host 127.0.0.1` | 仅监听本机。两个终端都登录实验室服务器。不要把未鉴权的服务直接暴露到公网 |
| `--port 8000` | 监听端口，改动时同步改客户端地址 |
| `--dtype half` | 用 FP16 运行这个模型，便于和昨天的精度设置对齐 |
| `--max-model-len 2048` | 单条序列输入和输出共用的上下文上限，包含模板。输入 1900 个 token 时，最多还可容纳 148 个输出 token |
| `--gpu-memory-utilization 0.70` | 这个实例按 GPU 总显存的 70% 规划执行预算，包含权重、运行开销和 KV Cache 等。不是 GPU 算力百分比。仅为示例，不能保证适合每张卡 |
| `--generation-config vllm` | 使用 vLLM 的生成默认值，避免模型仓库自带的 generation_config.json 干扰参数对照。实际部署可按模型建议设置 |

首次启动可能涉及下载、加载、编译和预热。用下一个终端确认服务能响应。实验结束在终端 A 按 Ctrl+C 停止服务。

### 终端 B，测试 OpenAI Compatible API

```bash
conda activate day12-vllm
curl -sS http://127.0.0.1:8000/v1/models
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"day12","messages":[{"role":"user","content":"用两句话解释为什么大模型推理需要 KV Cache。"}],"temperature":0,"max_completion_tokens":128,"stream":false}'
python day12_vllm.py chat
```

第一个请求是 GET，确认 `data` 里能找到模型 ID。第二个是 POST，`-d` 指定 JSON 请求体。第三行用 Python 客户端完成同类请求。OpenAI Compatible 表示服务遵守相应的接口约定，实际推理由你指定的服务器和模型执行，支持的功能和参数有差异。

| 路径 | 输入 | 典型用途 |
|---|---|---|
| GET /v1/models | 无需问题 | 列出可用模型 |
| POST /v1/completions | prompt 字符串 | 文本续写或已拼好模板的提示词 |
| POST /v1/chat/completions | messages 列表 | 有角色的对话 |

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
request = dict(
    model="day12",
    messages=[{"role": "user", "content": "用两句话解释为什么大模型推理需要 KV Cache。"}],
    temperature=0,
    max_completion_tokens=128,
)
response = client.chat.completions.create(**request)
print(response.choices[0].message.content)
print(response.choices[0].finish_reason)
print(response.usage)
```

这里的 EMPTY 是本机未启用鉴权时给 SDK 的占位值。若服务配置了访问密钥，应传该服务的密钥。base_url 决定请求发往哪里。若你的 Mac 是客户端，127.0.0.1 代表 Mac 自己，可先在 Mac 上运行 `ssh -N -L 8000:127.0.0.1:8000 用户名@实验室服务器`，保留终端，再访问本机端口。

**如何读响应**　`choices[0]` 是第一份候选。结束原因 `stop` 常指碰到 EOS 或停止条件，`length` 常指触及长度上限。`usage.prompt_tokens` 包含模板等输入，`usage.completion_tokens` 是生成数量。多轮 Chat Completions 通常由客户端重新提交历史，缓存复用不能替你维护对话。

### 多轮对话如何组织

```python
history = [
    {"role": "system", "content": "用简短的中文回答。"},
    {"role": "user", "content": "什么是 GPU？"},
    {"role": "assistant", "content": "GPU 是擅长并行计算的处理器。"},
    {"role": "user", "content": "它与 CPU 的执行方式有何区别？"},
]
answer = client.chat.completions.create(
    model="day12", messages=history, temperature=0, max_completion_tokens=128
)
print(answer.choices[0].message.content)
```

`system` 设定回答要求，`user` 提供问题，`assistant` 保存之前的模型回答。把前三条消息去掉，最后一句的「它」就失去了明确指代。历史越长，通常需要处理的输入 token 也越多。

## 4. Streaming 和第一个 token（45 分钟）

同一个问题可以等全文返回，也可以保持 HTTP 连接，通过 SSE（Server-Sent Events）持续收到新增片段。接着上面的 Python 代码运行。

```python
from time import perf_counter

start = perf_counter()
first = None
stream = client.chat.completions.create(
    **request, stream=True, stream_options={"include_usage": True}
)
for chunk in stream:
    if chunk.usage is not None:
        print("\n用量", chunk.usage)
    if not chunk.choices:
        continue
    part = chunk.choices[0].delta.content
    if part:
        if first is None:
            first = perf_counter()
        print(part, end="", flush=True)
end = perf_counter()
if first is not None:
    print(f"\n首段正文 {1000*(first-start):.1f} ms")
print(f"总耗时 {1000*(end-start):.1f} ms")
```

也可以直接运行 `python day12_vllm.py stream --repeat 4`。脚本串行发送请求，第一轮用来观察预热影响。想直接看 SSE，可把前面 curl 命令加上 `-N` 并把 JSON 中的 `false` 改成 `true`。

| 假设接收时间 | API 片段（简化） | 客户端行为 |
|---|---|---|
| 40 ms | role=assistant，正文为空 | 不显示，不计为正文首片 |
| 120 ms | content="KV" | 记录首次收到正文，显示 KV |
| 150 ms | content=" Cache" | 直接拼接，保留空格 |
| 之后 | 更多正文 | 持续显示 |
| 900 ms | 结束和用量统计 | 记录总耗时，读取实产 token 数 |

**三个时间指标**

- TTFT（Time To First Token）衡量等待首个 token 的时间。脚本记录从客户端开始请求到收到第一段非空正文的时间。它包含传输、排队、输入处理、Prefill 等影响，和引擎内部首 token 时间可能不同。
- E2E（End-to-End Latency）是请求开始到完整接收结束的时间。Streaming 改变内容何时交付，无法保证总耗时降低。
- TPOT（Time Per Output Token）可按 `(E2E - TTFT) / (输出 token 数 - 1)` 估算，输出超过 1 个 token 才有意义。假如 E2E 为 900 ms，首段正文 120 ms，输出 27 个 token，则估算为 780 / 26 = 30 ms/token。

首个事件可能只有角色信息，最后的统计事件可能没有 choices。一个片段可能对应多个 token，一个 token 也未必形成完整可显示字符。不要通过 chunk 数、字符数或空格数统计 token。脚本流式计时还包含客户端打印和收尾开销，适合观察现象。正式压测应关闭逐片打印，固定输入输出分布并记录并发数、缓存状态和多次统计值。

## 5. Sampling Parameters 怎样改变答案（45 分钟）

模型每步产生一个长度等于词表大小的 logits 向量。以「中国的首都是」为例，假设把候选简化成四个 token。真实分词可能把一个城市拆成多个 token。

| 候选 | 假设概率 | 从大到小累加 |
|---|---:|---:|
| 北京 | 0.60 | 0.60 |
| 上海 | 0.25 | 0.85 |
| 南京 | 0.10 | 0.95 |
| 广州 | 0.05 | 1.00 |

以下按一次只改一个因素讨论。

- **temperature**　温度 T 大于 0 时，先把 logits 除以 T 再做 softmax。T=1 保持原分布。T=0.5 相当于把原概率平方再归一化，北京约为 82.76%。更高温度会让分布更平。vLLM 中 T=0 走贪心选择，直接取最高分，不实际做除零运算。
- **top_k**　限制候选个数。T=1、top_k=2 时只保留北京和上海。归一化后分别约为 70.59% 和 29.41%。可用 -1 关闭此限制。
- **top_p**　限制累计概率。T=1、top_p=0.80 时保留前两个，因为 0.60 未达到阈值，0.85 已达到。若下一步第一名就占 0.92，只需保留一个。top_p=1 不做此截断。
- **max_tokens / max_completion_tokens**　新生成 token 的上限。它们不能强制生成满指定长度。离线 SamplingParams 用前者，在线 Chat Completions 示例用后者。旧版在线接口也常见 max_tokens。
- **stop**　可传停止字符串列表，例如 `["<END>"]`。若模型输出这一标记，可以提前结束。设置常见字符或换行可能导致意外截断。
- **frequency_penalty / presence_penalty**　取正值时，前者根据已经生成的次数惩罚重复 token，后者关注是否出现过。过高会损害代码、公式和专有名词的准确性。
- **repetition_penalty**　vLLM 扩展参数，还可考虑输入中出现过的 token。1.0 表示不施加该惩罚。不要同时大幅调整多个惩罚项。
- **seed / n**　seed 控制随机数来源，n 控制候选份数。相同 seed 不能保证跨版本、硬件和调度方式得到完全相同的输出。

OpenAI SDK 传 vLLM 扩展参数的例子如下。此处重新指定正温度，避免贪心掩盖筛选效果。

```python
reply = client.chat.completions.create(
    model="day12", messages=request["messages"],
    temperature=0.8, top_p=0.9, max_completion_tokens=128,
    extra_body={"top_k": 20, "repetition_penalty": 1.05},
)
print(reply.choices[0].message.content)
```

### 两个可以直接复现的对照实验

```bash
python day12_vllm.py chat --limit 8
python day12_vllm.py chat --limit 128
P='给一款帮助程序员学习 CUDA 的应用起一个有趣的中文名字，只给名字。'
python day12_vllm.py chat --prompt "$P" --temperature 0 --repeat 3
python day12_vllm.py chat --prompt "$P" --temperature 0.9 --repeat 3
python day12_vllm.py chat --prompt "$P" --temperature 0.9 --top-p 0.8 --repeat 3
```

先看输出是否截断和 finish_reason，再看同一问题的重复度。第二组和第三组随机采样条件只差 top_p。三次结果相同也是可能的，不能用三次请求证明某参数一定更好。

## 6. 复盘和排错（30 分钟）

| 故障或疑问 | 优先检查 |
|---|---|
| Connection refused | 终端 A 是否仍在加载或已退出，端口、主机或 SSH 转发是否正确 |
| 404 或找不到模型 | GET /v1/models 里的 id、请求 model 和 --served-model-name 是否一致，base_url 是否只包含一次 /v1 |
| 上下文超限 | 把聊天模板和历史也算进 prompt，缩短输入或减少输出上限 |
| 启动时可用显存不足 | 看 nvidia-smi 和之前的 Python 进程。不要终止他人的任务。换空闲卡，或在能装下模型的前提下降低预算 |
| 预算内 KV Cache 装不下单条序列 | 先减小 max_model_len，或在确有空闲显存时增加预算。降低显存比例反而可能让此问题更严重 |
| 流式结果一次性显示 | 核对 stream=True、print 的 flush=True、curl -N，以及中间代理是否缓冲 |
| 同样的问题，离线和在线答案不同 | 先核对模型、模板、完整消息、生成配置、精度和采样参数，再考虑底层数值差异 |

记录时使用同一模型、同一模板和提示词。非流式调用只能直接测总耗时。相同前缀反复运行时可能命中前缀缓存，不应把变快全部归因于 Streaming。要研究并发吞吐，另做并发压测，不能把 --repeat 当作并发数。

| 模式 | 输入 token | 输出 token | 首段正文 ms | 总耗时 ms | 结束原因 |
|---|---:|---:|---:|---:|---|
| chat，限制 8 | | | 不可直接测 | | |
| chat，限制 128 | | | 不可直接测 | | |
| stream，限制 128 | | | | | |

**合上笔记，试着讲清楚下面三件事。**

1. C 能在 B 完成前加入，靠的是每轮可调整批次的调度机制。分页 KV 管理负责给它安排存储空间。
2. 客户端传的是 messages，模型接收的是 token ID。中间经过聊天模板和 tokenizer。收到的 delta 是新增内容。
3. 既要看用户多久看到第一段正文，也要看完成整条请求用了多久。更早看到正文并不能证明 GPU 每秒生成了更多 token。

## 7. 源码阅读与面试自测

### 源码阅读路线

| 文件 | 入口 | 读完要回答的问题 |
|---|---|---|
| `vllm/entrypoints/llm.py` | `LLM.__init__`、`chat`、`generate` | 哪些工作只需要初始化一次？两类输入分别在哪里处理？ |
| `vllm/sampling_params.py` | `SamplingParams` | 温度为零时，采样策略如何变化？ |
| `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` | 哪些请求正在等待？本轮还能安排多少 token？何时申请 KV 块？ |

### 六道面试题

**1. vLLM 为什么有机会提高吞吐量？**

连续批处理让空出的执行资源可用于其他请求。分页管理减少显存碎片和不必要的预留，有利于容纳更多并发序列。实际提升需要在相同模型、精度、输入输出分布和硬件下测量。

**2. 什么时候用离线推理，什么时候启动服务？**

已有一批待标注数据时，用离线接口更直接。多个应用要随时提交请求时，可以启动常驻服务并统一处理排队、调度和返回结果。

**3. 为什么小模型启动后也可能占用很多显存？**

以约 15 亿参数的 FP16 模型为例，仅权重约为 30 亿字节，即约 2.8 GiB。引擎还会准备 KV Cache 池、中间张量和运行时资源。观察缓存池使用率比仅看进程显存更有助于判断并发余量。

**4. 为什么流式输出让人感觉更快？**

用户在全文生成完之前就能阅读前面的内容。判断生成速度有没有提高，还要看相同输出长度下的 TPOT 和实际吞吐量。

**5. 为什么温度为零时，修改 Top-P 可能观察不到变化？**

vLLM 在零温度时使用贪心选择。要研究候选筛选效果，可固定正温度，再单独改变 Top-P 或 Top-K。

**6. 首段文字等很久和后续文字不断卡顿，应分别优先查什么？**

首段慢时先看排队、提示词长度、分词和 Prefill。后续慢时先看 Decode、显存带宽、并发调度和客户端缓冲。结合服务端指标区分计算与网络开销。

## 8. 复习速查表

| 术语 | 一句话记忆 |
|---|---|
| API Server | 接收 HTTP 请求，处理输入并返回结果 |
| Engine Core | 组织请求调度、缓存管理和模型执行 |
| Scheduler | 决定本轮给哪些请求多少 token 预算 |
| GPU Worker | 在 GPU 上执行模型计算 |
| Prefill | 处理输入，建立 KV Cache 并产生首个预测所需的分数 |
| Decode | 利用已有缓存，继续逐步生成 |
| Continuous Batching | 每轮有机会调整参与计算的请求 |
| PagedAttention | 通过块表访问分散存储的 KV Cache |
| Streaming | 让客户端逐步接收新增内容 |
| Temperature | 改变候选概率的集中程度 |
| Top-K / Top-P | 分别按数量和累计概率筛选候选 |
| TTFT / TPOT / E2E | 首 token 等待、后续每 token 平均耗时、整次请求耗时 |
| 输出吞吐量 | 观察窗口内所有请求生成的 token 总量除以窗口时长 |

### 参考资料

- [Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) 与 [GPU 安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) 用于安装、离线批处理和服务启动。
- [V1 架构](https://docs.vllm.ai/en/stable/design/arch_overview/) 对照 API Server、Engine Core 和 Worker。打开与你安装版本匹配的源码，先看 `vllm/entrypoints/llm.py` 里的 chat 和 generate，再看 `vllm/v1/core/sched/scheduler.py` 里的 schedule。第一遍只标出请求从哪里进来、谁选择本轮工作、结果交给谁。
- [OpenAI 兼容接口](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/) 与 [服务参数](https://docs.vllm.ai/en/stable/cli/serve/) 用于核对请求字段和启动选项。
- [SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) 与 [在线性能测试](https://docs.vllm.ai/en/latest/benchmarking/cli/) 用于核对采样和指标。
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180) 建议先读图示和 KV Cache 管理部分，再看[当前实现说明](https://docs.vllm.ai/en/stable/design/paged_attention/)。

文档以官方 stable 接口为参考，版本差异以本机 `vllm --version` 和对应版本文档为准。


## 附录 ｜ 完整实验脚本

将下方代码保存为 `day12_vllm.py`。运行 `python day12_vllm.py --help` 查看参数。先运行 `offline`，进程退出后按第 3 节启动常驻服务，再运行 `chat` 和 `stream`。若调整服务器端口或模型别名，记得同步修改 `online()` 中的地址和模型名。

```python
"""Day 12: python day12_vllm.py --help. Run offline before starting the server."""
import argparse
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QUESTION = "用两句话解释为什么大模型推理需要 KV Cache。"


def messages(question):
    return [{"role": "user", "content": question}]


def offline(args):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="half", max_model_len=2048,
              gpu_memory_utilization=args.memory, generation_config="vllm")
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            top_k=args.top_k, max_tokens=args.limit)
    batch = [messages(args.prompt), messages("用一句话解释什么是 Prefill。")]
    outputs = llm.chat(batch, params)
    for conversation, request in zip(batch, outputs):
        answer = request.outputs[0]
        print("\n问题", conversation[0]["content"])
        print("回答", answer.text)
        print("输出 token 数", len(answer.token_ids), "结束原因", answer.finish_reason)


def online(args):
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY",
                    max_retries=0, timeout=120.0)
    options = dict(model="day12", messages=messages(args.prompt),
                   temperature=args.temperature, top_p=args.top_p,
                   max_completion_tokens=args.limit, extra_body={"top_k": args.top_k})
    if args.mode == "stream":
        options.update(stream=True, stream_options={"include_usage": True})
    for run in range(args.repeat):
        print(f"\n第 {run+1} 次请求", flush=True)
        first = usage = reason = None
        start = time.perf_counter()
        result = client.chat.completions.create(**options)
        if args.mode == "chat":
            end = time.perf_counter()
            print(result.choices[0].message.content)
            reason, usage = result.choices[0].finish_reason, result.usage
        else:
            for chunk in result:
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                reason = choice.finish_reason or reason
                part = choice.delta.content
                if part:
                    if first is None:
                        first = time.perf_counter()
                    print(part, end="", flush=True)
            end = time.perf_counter()
            print()
            if first is not None:
                print(f"首个非空文本片段 {(first-start)*1000:.1f} ms")
            else:
                print("没有收到非空文本片段")
        print(f"客户端总耗时 {(end-start)*1000:.1f} ms，结束原因 {reason}")
        if usage is not None:
            n = usage.completion_tokens
            print("输入 token 数", usage.prompt_tokens, "输出 token 数", n)
            if first is not None and n > 1:
                print(f"客户端估算 TPOT {(end-first)*1000/(n-1):.2f} ms/token")


def main():
    parser = argparse.ArgumentParser(description="vLLM 单卡教学实验。chat 和 stream 需要先启动 day12 服务。")
    parser.add_argument("mode", choices=["offline", "chat", "stream"])
    parser.add_argument("--model", default=MODEL, help="仅 offline 使用，可填本地模型目录")
    parser.add_argument("--memory", type=float, default=0.7, help="仅 offline 使用")
    parser.add_argument("--prompt", default=QUESTION)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--repeat", type=int, default=1, help="在线请求次数，串行发送")
    args = parser.parse_args()
    if args.limit < 1 or args.repeat < 1 or not 0 < args.memory <= 1:
        parser.error("limit 和 repeat 要为正整数，memory 应在 (0,1] 范围内")
    if args.temperature < 0 or not 0 < args.top_p <= 1 or args.top_k < -1:
        parser.error("temperature 应非负，top-p 应在 (0,1] 内，top-k 应至少为 -1")
    if args.mode == "offline":
        offline(args)
    else:
        online(args)


if __name__ == "__main__":
    main()
```
