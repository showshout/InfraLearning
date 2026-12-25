# Day 13｜vLLM V1 整体架构与源码调用链

**今天的目标**　给你一条在线聊天请求，你能画出它从 HTTP 入口到 GPU、再从 GPU 回到客户端的路径。给你一个调度批次，你能说清每个请求本轮算几个位置、为什么能生成或不能生成新 Token。

**阅读基线**　以下对应 vLLM **v0.11.0 的 V1**。V1 是引擎架构，v0.11.0 是软件版本。以单卡、单条候选序列、普通自回归文本生成、同步调度为主线，暂时忽略推测解码、流水线并行、多模态和远端 KV 传输。演算假设没有前缀缓存命中、抢占或提前停止。下面的 Token、块号、时间顺序均为教学示例。

## 1. 从前几天学过的内容出发

- Day 10 的 Attention 解释了一个新位置的 Query 怎样读取历史 Key 和 Value。今天要追踪的是它如何找到属于这条请求的历史 KV。
- Day 11 的 Hugging Face `generate()` 把多次前向、选 Token 和停止判断包在一次调用里。在线服务还要处理不同时间到达、不同时间结束的请求。
- Day 12 的 `stream=true` 让客户端逐步看到结果。今天要弄清楚采样出的整数 ID 如何成为屏幕上的文字。

先想象你写了一个服务，接到 A 的请求就一直运行 `model.generate()`，生成完 500 个 Token 才开始处理 B。即使 B 只需要一句话，也得排在 A 后面。vLLM 把生成过程拆到一次次引擎迭代中，每轮重新考虑哪些请求可以一起算。这里的基本单位是 **step（一次引擎迭代）**。一个 step 可以推进多个请求，同一个请求通常跨越多个 step。

## 2. 六个核心组件与三段连接

| 组件 | 它负责回答的问题 | 主要操作与结果 |
|---|---|---|
| API Server | 谁在请求什么，结果往哪发？ | 解析 HTTP，校验参数，组织聊天模板和分词，返回 JSON 或事件流 |
| Engine Core | 现在有哪些工作，下一轮怎样推进？ | 接收新增和取消消息，调用调度、执行、状态更新，把结果交回前端 |
| Scheduler | 这一轮算哪些请求，各算几个位置？ | 维护 waiting、running，检查预算和缓存，生成 SchedulerOutput |
| KV Cache Manager | 各请求已经存了哪些 KV，还需要哪些块？ | 查可复用前缀，分配槽位，维护块引用，释放请求占用 |
| GPU Worker | 由哪个设备和执行环境完成任务？ | 初始化设备和通信环境，组织加载模型和初始化缓存，调用本卡的 Runner |
| Model Runner | 如何把调度计划变成模型能计算的张量？ | 准备输入 ID、位置和注意力元数据，执行前向，计算 logits 并调用采样器 |

源码里还会碰到三个连接点。

1. **AsyncLLM 和 EngineCoreClient** 在前端接收生成任务，登记每条请求的输出通道，向核心发送消息。多进程在线路径可通过 ZeroMQ 通信。
2. **Executor** 让 Engine Core 用同一套调用方式驱动单卡或多卡 Worker。单卡 UniProcExecutor 可以在当前引擎进程直接调用 Worker。图中的组件数不能用来推断进程数。
3. **OutputProcessor** 按请求 ID 找回前端状态，进行增量反分词，处理停止字符串，将结果送给对应的生成协程。

下图是逻辑关系。虚线表示结果返回。没有画出所有通信线程和封装类。

```mermaid
flowchart TD
    U["客户端"] -->|"HTTP"| A["API Server"]
    A --> F["AsyncLLM / EngineCoreClient"]
    F -->|"EngineCoreRequest"| E["Engine Core"]
    E -->|"schedule"| S["Scheduler"]
    S <-->|"查询和分配块"| K["KV Cache Manager"]
    S -->|"SchedulerOutput"| E
    E --> X["Executor"]
    X --> W["GPU Worker"]
    W --> R["GPUModelRunner"]
    R --> M["模型前向与采样"]
    M -.->|"经 Runner、Worker 和 Executor 返回"| E
    E -->|"update_from_output"| S
    E -.->|"EngineCoreOutputs"| O["前端 OutputProcessor"]
    O -.->|"按请求分发"| A
    A -.->|"SSE 或 JSON"| U
```

## 3. 请求入队之前发生了什么

沿用昨天的服务，可以用下方请求观察返回结果。请把模型名换成服务实际暴露的名称，可从 `GET /v1/models` 查看。假设本地端口为 8000 且服务未要求密钥。

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "YOUR_SERVED_MODEL",
    "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
    "temperature": 0,
    "max_tokens": 3,
    "stream": true
  }'
```

这里用 3 故意限制输出长度，便于追踪，模型可能来不及讲完。实际分词与回答取决于模型和聊天模板。

### 3.1 API Server 和聊天处理器

入口 `POST /v1/chat/completions` 在 `entrypoints/openai/api_server.py`。路由把请求交给 `OpenAIServingChat.create_chat_completion()`。

- **套用聊天模板**。用户传入的是角色与文本组成的消息列表。模板按模型约定插入角色标识、分隔符以及开始回答的提示。相同问题用不同模板，输入长度可能不同。
- **分词**。Tokenizer 将序列转成 `prompt_token_ids`。输入字数、消息数和 Token 数是三种不同的量。
- **构造采样参数**。本例的 `temperature=0` 对应贪心选择，`max_tokens=3` 限制最多生成三个新 Token。它不限制每轮处理的输入位置数。
- **调用生成接口**。在线 V1 常见的 `engine_client.generate()` 进入 `AsyncLLM.generate()`。这是异步生成器，消费它时才开始推进其中的代码。

### 3.2 两种队列要分清

`AsyncLLM.add_request()` 调用输入处理逻辑，形成 `EngineCoreRequest`。在 `_add_request()` 中先向 OutputProcessor 登记请求与输出通道，再通过 `engine_core.add_request_async()` 发往核心。先登记，才能在结果很快返回时找到接收方。

| 位置 | 里面装的是什么 | 拿出来之后怎么办 |
|---|---|---|
| Engine Core 的输入消息队列 | 新增、取消等消息 | 按消息类型分发，新增请求进入调度器 |
| Scheduler.waiting | 已经登记、等待调度的 Request | 首次获准运行或抢占后恢复时进入 running |
| 前端每条请求的输出通道 | 该请求的 RequestOutput | 对应的异步生成器取走增量结果 |

`Scheduler.add_request()` 将请求加入 `waiting`，并用请求 ID 在 `requests` 中登记。**请求已入队**、**本轮被选中**、**GPU 完成计算**是三个时间点。用 Day 3 的生产者消费者模型理解这些边界会很自然。

## 4. 先读全局，再钻入每个模块

`v1/engine/core.py` 里有两层循环逻辑。外层 `EngineCoreProc.run_busy_loop()` 处理输入，再通过 `_process_engine_step()` 调用选定的 `step_fn`，将输出放入返回队列。没有工作时可以阻塞等待输入。

对于今天的普通路径，先读 `EngineCore.step()`。下面是语义伪代码，省略错误处理、统计、批次队列和控制分支。

```python
# 伪代码，帮助定位职责
def step():
    if not scheduler.has_requests():
        return
    plan = scheduler.schedule()
    result = model_executor.execute_model(plan)
    outputs = scheduler.update_from_output(plan, result)
    return outputs
```

这三次调用分别对应 **决定工作量、执行工作、根据实际结果更新请求**。真实代码通过错误记录包装器调用执行器。若看到 `step_with_batch_queue()`，先记住它允许把提交任务和收取结果分开，第一遍可以先跳过。

为什么更新时同时需要 plan 和 result？前者记录本轮安排了谁、算了多少位置，后者告诉调度器实际返回了哪些 Token。一条请求本轮处理了 100 个输入位置，也可能没有一个可交付的输出 Token。

## 5. Scheduler 到底调度什么

### 5.1 把 Prefill 和 Decode 放到同一个算式里

对一条没有前缀命中、没有推测解码和异步占位的普通请求，在两轮之间观察下面几个量。

| 字段 | 含义 |
|---|---|
| `num_prompt_tokens` | 提示词长度，包含模板产生的 Token |
| `num_output_tokens` | 已经接受的输出 Token 数 |
| `num_tokens` | 当前已知的序列长度，等于输入长度加已接受输出长度 |
| `num_computed_tokens` | 引擎记录的已推进位置数，注意它是调度记账字段 |
| `num_scheduled_tokens[req_id]` | 本轮安排给该请求的计算位置数 |

在上述简化条件下，待算位置数约为 `num_tokens - num_computed_tokens`。实际分配还要受本轮预算、上下文上限、缓存容量和分块策略影响。源码中运行中请求的表达式还包含 `num_tokens_with_spec` 和 `num_output_placeholders`。

**关键细节**　在这个版本里，调度器构造好 SchedulerOutput 后，就能先把预定的位置计入 `num_computed_tokens`。所以在调度器内部打断点看到这个数增加，不能据此断言 GPU 已经执行完毕。下表统一在每轮结果已接受时观察。

### 5.2 一条请求 A，四个输入，生成三个输出

把模板和分词后的输入简写成 `[p0,p1,p2,p3]`，假设输出依次为 `y1,y2,y3`。假设预算充足，未提前遇到 EOS。

| 时刻 | 本轮送给模型的新位置 | 本轮接受的输出 | 已知序列长度 | 已推进的位置数 | 下轮还需做什么 |
|---|---|---|---:|---:|---|
| 入队 | 无 | 无 | 4 | 0 | 算 4 个提示词位置 |
| 第 1 轮 | p0、p1、p2、p3 | y1 | 5 | 4 | 算 y1 |
| 第 2 轮 | y1 | y2 | 6 | 5 | 算 y2 |
| 第 3 轮 | y2 | y3 | 7 | 6 | 已达到生成上限，结束 |

第 1 轮模型对四个输入位置做前向。最后一个位置 p3 的隐藏状态投影到词表，给出 **p3 后面接什么** 的分数。采样选出 y1，这时 y1 只是选出的 ID。第 2 轮 y1 才作为输入经过各层，生成自己的 Q、K、V，并利用历史 KV 预测 y2。

因此，**第一个输出通常来自最后一段 Prefill**。若提示词一次算完，生成 N 个新 Token 通常需要一次 Prefill 和 N−1 次后续 Decode。最后一个输出已经满足停止条件时，不必再计算它自己的 KV。若 Prefill 被切成 K 轮，且其余条件不变，则总计 K+N−1 轮该请求参与的计算。排队和被跳过的全局轮次需要另算。

### 5.3 两条请求一起跑，观察连续批处理

假设每轮最多处理 4 个位置，最多容纳 2 条运行请求，允许分块 Prefill。A 沿用上例。B 在第 2 轮调度前到达，有 5 个输入位置，最多生成 2 个输出。这里的预算仅用于纸面推演。

| 全局轮次 | A 本轮输入 | B 本轮输入 | 消耗预算 | 交付给 A | 交付给 B |
|---|---|---|---:|---|---|
| 1 | p0…p3 | 尚未到达 | 4/4 | y1 | — |
| 2 | y1 | b0、b1、b2 | 4/4 | y2 | — |
| 3 | y2 | b3、b4 | 3/4 | y3，结束 | z1 |
| 4 | 已退出 | z1 | 1/4 | — | z2，结束 |

第 2 轮特别重要。A 在 Decode，B 在 Prefill，二者共同构成本轮的计算批次。B 的提示词还缺两个位置，此时预测 b2 后面接什么不能作为 B 的回答。该版 Runner 可以统一采样后丢弃未完成 Prefill 请求的无效结果，可搜索 `discard_request_indices`。

- **Continuous Batching（连续批处理）** 允许请求在迭代边界加入和退出，B 不必等 A 整条完成。
- **Chunked Prefill（分块预填充）** 将长提示词分成若干段，给同轮其他请求留出预算。切分会影响首 Token 延迟和生成间隔之间的取舍。
- **统一调度** 解释了为什么在 `schedule()` 中不容易找到两套独立的 prefill 和 decode 主循环。两者都可表述成“这条请求还差多少位置”。

### 5.4 读 schedule() 时盯住三类限制

1. **本轮位置预算**。通常看 `max_num_batched_tokens` 对应的调度预算。一个请求可消耗多个位置。以第 2 轮为例，批里有 2 条请求、4 个输入位置、1 个有效输出。
2. **运行请求容量**。`max_num_seqs` 约束并发序列容量。即使还有位置预算，运行集合已满也可能无法接纳新请求。
3. **缓存与上下文**。请求还需有可用的 KV 槽位，长度受 `max_model_len` 等限制。不能直接把并发数乘最大长度当作每轮工作量。

此版常规路径先看 running，再在条件允许时从 waiting 接纳请求。对 running 请求，若分配失败，可能抢占某条请求、释放其块并将其放回等待队列，恢复时可能重算。对等待请求，分配失败也可能只是延后接纳。别把任一种情况简单理解成直接报显存溢出。

## 6. KV Cache Manager 怎么把请求和显存联系起来

### 6.1 分清三件事

- **模型权重** 是很多请求共用的参数。
- **KV 张量** 是 Attention 从各层输入计算出来的历史 Key 和 Value，数据实际存放在设备侧缓存中。
- **块表和分配信息** 描述请求的逻辑位置对应哪些物理块。管理器负责块的归属和使用情况，实际读写 KV 由执行端的算子完成。

### 6.2 手算一次地址映射

为便于演算，假设每块容纳 4 个 Token 位置，按单一缓存组考虑。A 的块表为 `[7, 2]`。块号与位置都从 0 开始。真实块大小和缓存布局取决于后端与配置。

| A 的逻辑位置 | 输入 | 逻辑块号 | 物理块号 | 块内偏移 |
|---:|---|---:|---:|---:|
| 0 | p0 | 0 | 7 | 0 |
| 1 | p1 | 0 | 7 | 1 |
| 2 | p2 | 0 | 7 | 2 |
| 3 | p3 | 0 | 7 | 3 |
| 4 | y1 | 1 | 2 | 0 |
| 5 | y2 | 1 | 2 | 1 |

```python
block_table = [7, 2]
position = 5
logical_block, offset = divmod(position, 4)
physical_block = block_table[logical_block]
assert (physical_block, offset) == (2, 1)
```

第 1 轮写满块 7。第 2 轮计算 y1 时需要新块，管理器分得块 2。第 3 轮计算 y2 仍使用块 2，因为还有空位。**分配一个 Token 的槽位不一定需要新分配一个块。** 单条序列在逻辑上连续，物理块可以不相邻。与 Day 4 的分页思想类似，这里由推理框架显式管理块和映射。

### 6.3 三个最值得看的接口

| 接口 | 典型时机 | 需要理解的动作 |
|---|---|---|
| `get_computed_blocks()` | 接纳等待中的请求时 | 查询有多少前缀位置已有可复用的完整块 |
| `allocate_slots()` | 准备推进请求时 | 检查容量，为新位置准备块，已有尾块可继续使用 |
| `free()` | 结束或抢占时 | 解除请求对块的占用，允许块再次使用 |

启用前缀缓存后，若两条请求共享相同可缓存前缀，后者可复用已有块，减少重复 Prefill。这个版本还会为获得下一 Token 的 logits 保留重算空间，即使完整输入都出现过，也不能指望直接从 KV 中读出下一 Token 的分布。

释放请求占用通常改变框架内部的块使用情况。有引用的共享块仍会保留，空闲块也可能保留可复用内容。因此，完成一次请求后 `nvidia-smi` 进程显存基本不变，并不能单独证明有内存泄漏。回想 Day 2 的内存池即可理解。

## 7. 从 SchedulerOutput 到 GPU 前向

### 7.1 调度计划是怎样的数据

第 2 轮可以先想象成下列信息，省略了真实结构中的许多字段。

```python
# 概念示意，不是构造真实 SchedulerOutput 的代码
num_scheduled_tokens = {"A": 1, "B": 3}
total_num_scheduled_tokens = 4
```

`scheduled_new_reqs` 携带执行端首次需要的请求数据。`scheduled_cached_reqs` 传递执行端已经认识的请求的更新信息。“执行端已保存该请求状态”和“命中了跨请求的 KV 前缀缓存”是两件不同的事。`finished_req_ids` 用于通知执行端清理已结束的请求状态。

### 7.2 Worker 和 Runner 的分工

Executor 调用 Worker 的 `execute_model()`。Worker 知道自己负责的设备和并行角色，负责组织设备初始化、加载、缓存初始化等资源工作。GPUModelRunner 负责把本轮输入变成实际前向操作，它也承担具体的模型加载和缓存张量初始化工作。加载权重是启动阶段的工作，无需每个请求重复做。

按第 2 轮的例子，一种简化的打包方式如下。真实实现可能调整顺序、增加填充或使用 CUDA Graph。

| 数组 | 教学值 | 含义 |
|---|---|---|
| input_ids | [y1, b0, b1, b2] | 本轮需要新计算的四个 Token |
| positions | [4, 0, 1, 2] | 各 Token 在所属序列内的位置 |
| query_start_loc | [0, 1, 4] | 第一个请求用区间 [0,1)，第二个用 [1,4) |
| seq_lens | [5, 3] | 计算这一轮后，各请求可见的序列长度 |

**为什么拼起来不会互相看到内容？** 注意力后端还收到请求边界、每个请求的块表、序列长度和因果约束。A 的 y1 可读取 A 的历史位置。B 的 b1 只能看到 B 的 b0 和 b1。拼在同一批里只代表一起计算。

### 7.3 从隐藏状态到 Token ID

在常见只需生成下一 Token 的情形下，模型输出各位置的隐藏状态。Runner 挑出需要计算词表分数的位置，通过模型的 `compute_logits()` 得到分数，再调用 `_sample()`。若隐藏维度是 H，词表大小是 V，那么一个目标位置的隐藏向量长度为 H，对应的 logits 长度为 V。

假设某个位置只考虑三个候选，分数为“北” 5.0、“南” 2.0、“上” 1.0。没有额外惩罚或约束时，贪心选择最高分的“北”。温度大于零时，可以按温度缩放分数、按 top-k 或 top-p 保留候选，再按照概率采样。最终得到的是整数 Token ID。一次采样不等于一次字符串拼接，也不要求一个 Token 恰好对应一个汉字。

## 8. 返回路径与结束条件

1. 执行端将本轮采样 ID、请求与批内索引的对应关系等放在 `ModelRunnerOutput` 中返回。
2. `Scheduler.update_from_output()` 找到每条请求，追加有效输出，检查 EOS、停止 Token、长度上限等，清理结束请求并生成面向前端的 `EngineCoreOutputs`。
3. 前端后台任务通过 `get_output_async()` 收结果。`OutputProcessor.process_outputs()` 按请求 ID 找到状态，增量反分词，处理文本停止串并写入各自的输出通道。若前端检测到停止串，可通知核心终止剩余工作。
4. `AsyncLLM.generate()` 逐次交付 `RequestOutput`。Chat 处理器在流式模式下将其转换为 SSE 事件，最后发出 `[DONE]`。非流式模式下，客户端等完整 JSON 返回。

一个 SSE 事件可能只携带角色、结束原因，也可能合并多个 Token 的内容。多字节字符和停止字符串缓冲都会影响可见文本。测量首个可见文本延迟时，应区分第一个 HTTP 事件和第一个非空内容增量。

## 9. 动手实验｜用纯 Python 验证四轮调度

下面模拟第 5 节的预算和输出规则，只需要 Python 3。它没有真实模型、KV 分配、通信、抢占或异步调度。输出名称由计数器产生，用于核对推演。

```python
from dataclasses import dataclass

@dataclass
class Request:
    name: str
    prompt: int
    limit: int
    computed: int = 0
    generated: int = 0

    @property
    def known(self):
        return self.prompt + self.generated

arrivals = {1: [Request("A", 4, 3)], 2: [Request("B", 5, 2)]}
running = []
trace = []
for step in range(1, 5):
    running.extend(arrivals.get(step, []))
    budget = 4
    plan, output = {}, {}
    for req in running:
        n = min(req.known - req.computed, budget)
        if n <= 0:
            continue
        plan[req.name] = n
        budget -= n
        req.computed += n
        # 只有追上当前已知序列末尾，才交付一个新预测。
        if req.computed == req.known:
            req.generated += 1
            output[req.name] = req.generated
    running = [r for r in running if r.generated < r.limit]
    trace.append((plan, output))
    print(step, plan, output)

assert trace == [
    ({"A": 4}, {"A": 1}),
    ({"A": 1, "B": 3}, {"A": 2}),
    ({"A": 1, "B": 2}, {"A": 3, "B": 1}),
    ({"B": 1}, {"B": 2}),
]
assert not running
```

试着把预算改成 6，先移除旧的 trace 断言再运行。此时第 2 轮能让 A 算一个位置、B 算满五个位置，B 的首个输出提前到第 2 轮，第 3 轮两者都结束。模拟只能展示轮数变化，真实延迟还取决于每轮耗时。

## 10. 四小时源码阅读路线

如果本地版本不同，先用 `python -c "import vllm; print(vllm.__version__)"` 确认。无需改动 Day 12 的运行环境。下方链接指向同一版本的官方代码文档，打开后搜索函数名并展开源码即可。

| 时间 | 入口和关键词 | 读完能回答的问题 |
|---|---|---|
| 0–30 分钟 | [Engine Core](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/engine/core.html) 的 `step`、`run_busy_loop` | 外层循环与一轮工作是什么关系？ |
| 30–65 分钟 | [HTTP 路由](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/openai/api_server.html)、[Chat 处理器](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/openai/serving_chat.html)、[AsyncLLM](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/engine/async_llm.html) | 在哪里登记输出，在哪里发送输入？ |
| 65–125 分钟 | [Request](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/request.html)、[Scheduler](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/core/sched/scheduler.html)、[SchedulerOutput](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/core/sched/output.html) | 找到 waiting、running、token_budget 和记账更新，手算两条请求 |
| 125–155 分钟 | [KV Cache Manager](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/core/kv_cache_manager.html) | 一个请求如何获得或释放块？何时能复用？ |
| 155–195 分钟 | [Executor](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/executor/abstract.html)、[Worker](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/worker/gpu_worker.html)、[Runner](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/worker/gpu_model_runner.html)、[Sampler](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/sample/sampler.html) | 谁调用模型，在哪里得到新 ID，未完成的 Prefill 如何处理？ |
| 195–215 分钟 | 回到 `update_from_output`，再读 [OutputProcessor](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/engine/output_processor.html) 与 `chat_completion_stream_generator` | 哪一步把 Token ID 变成客户端看见的文字？ |
| 215–240 分钟 | 运行模拟，闭卷画调用链 | 为什么一轮能处理 4 个位置而只返回 1 个有效 Token？ |

如果还有一小时，可以在自己可修改的源码副本里给 `step()` 的三次调用前后加日志，只记录请求 ID、调度位置数、输出数量和结束原因。对照客户端的事件时间观察。不要把一条请求从到达到结束的总耗时直接当成 GPU Kernel 时间。

## 11. 自测与面试复述

1. **输入 100 个 Token，恰好生成 10 个，Prefill 一次算完，要多少次该请求参与的前向？** 10 次。首次算 100 个位置，后续 9 次各算一个位置，总共 109 个新位置。
2. **若每轮最多给这个请求 32 个位置呢？** Prefill 分 32、32、32、4 四轮，最后一轮才产生首个有效输出，之后再做 9 轮，共 13 轮。
3. **看到 running 就能确定它正在生成答案吗？** 不能。它可能还在分块 Prefill，也可能这一轮没有拿到预算。
4. **为什么要保留请求 ID？** 批次成员与顺序可变，执行结果需要映射回正确请求，前端再分发给对应客户端。
5. **首个 Token 很慢与后续间隔很大，各先看哪里？** 前者先分解排队、预处理、Prefill 和前端返回时间。后者先看每轮耗时、活跃序列数、调度间隔和抢占情况。两者都要结合实际日志或性能分析确认。

**一分钟复述**　在线聊天请求经前端处理成模型输入和采样参数，AsyncLLM 注册输出通道并把请求交给 Engine Core。核心循环每轮让调度器根据待算位置、可用预算和 KV 块安排批次。执行器调用 Worker，Runner 准备张量与注意力元数据，运行模型并采样。调度器接收有效结果，更新请求和回收资源。前端按请求 ID 增量反分词，流式返回文本。生成中途，新请求可以加入下一轮，已结束请求可以退出。
