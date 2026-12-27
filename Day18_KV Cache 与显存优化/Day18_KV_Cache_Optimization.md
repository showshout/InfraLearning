# Day 18　KV Cache 与显存优化

从 Day 14 的 Block 管理、Day 15 的调度和 Day 16～17 的性能指标出发，今天要解决一个部署问题。32 个用户同时阅读同一篇长文，每个人的问题略有不同。该给 GPU 准备多少 KV 空间？哪些计算可以省？怎样判断首个 token 为什么迟迟不来？

**本文的容量都是推导值，所有延迟示例均为假设。** 计算采用单 GPU、普通全注意力、各层同构、K 和 V 等维等精度、无额外预留。实现细节对应 vLLM v0.11.0 V1，模型取 Qwen2.5-7B-Instruct。1 KiB = 1024 B，1 MiB = 1024 KiB，1 GiB = 1024 MiB。

## 学习路线

| 你要解决的问题 | 阅读位置 | 学习成果 |
| --- | --- | --- |
| 模型能装进 GPU，还能跑多少请求？ | 第 1～5 节 | 从模型配置算出每 token 字节数、每块容量和理论并发 |
| 同一篇文档被多人提问，哪些状态可以共享？ | 第 6 节 | 画出块表，解释命中、释放、淘汰和抢占 |
| 命中率高，为什么首个 token 还是慢？ | 第 7～8 节 | 结合排队、Prefill 和客户端时间做对照实验 |
| 如何向面试官解释结果？ | 第 9 节和附录 | 复述公式的假设，用代码复核结果 |

> **先记住三个数字。** 本例每个已处理的 token 产生 56 KiB 的 KV。16 个位置构成一块，合计 896 KiB。8192 个位置恰好占 512 块，合计 448 MiB。三个数字都只计 KV 数据。

### GPU 显存花在哪里？

单卡部署时先分别估算权重、KV 和运行所需的其他显存。规划预算时各项只计一次，尤其要注意运行时的内存池和工作区可能重用同一片空间。

$$
M_{\mathrm{total}}\approx M_{\mathrm{weights}}+M_{\mathrm{KV\ pool}}+M_{\mathrm{other}}.
$$

| 项目 | 如何估计 | 需要留意 |
| --- | --- | --- |
| 权重 | 参数量 × 每参数存储字节数 | 精确 70 亿参数按 BF16 约为 14 GB，即 13.04 GiB。具体模型按实际参数量计算 |
| KV 池 | 可用块数 × 每块跨层字节数 | 引擎可能提前分配整个池，请求到来后再从池内取块 |
| 其余开销 | 看启动分析和压测峰值 | 激活、算子工作区、CUDA Graph、上下文及运行时开销 |

**使用两种口径。** 估算实例占用量时看整个池。规划还能接收多少请求时看池内剩余块。将活跃请求的 KV 再加到已分配的整个池上会造成重复计算。

## 1　先看一个 token 的生命周期

给模型一段“我 在 北京 读书”的输入，假设为了演示切成四个 token。每一层都把各位置的隐藏向量经不同投影得到 Q、K、V。Q 表达当前位置在查找什么，K 用于匹配，V 提供被汇总的信息。四个词只是示意，实际长度以 tokenizer 为准。

- Prefill 并行处理这四个位置，遵守因果掩码。各层的四组 K、V 写入缓存，最后位置的输出用来预测第一个生成 token。
- 假设采样得到“。”。下次前向传播处理“。”，构造它在各层的 Q、K、V。当前 Q 和包括当前位置在内的所有可见 K 计算分数，再用 softmax 权重对所有可见 V 加权求和。
- 历史位置看不到未来。在模型、位置和前文不变的条件下，历史 K、V 保持有效。未来位置会用自己的 Q，通常无需保存旧 Q。刚采样出的 token 要等下一次送入模型才产生自己的 KV。

单个查询头的计算可以写成

$$
o_t=\mathrm{softmax}\left(\frac{q_t K_{1:t}^{\mathsf T}}{\sqrt d}\right)V_{1:t}.
$$

这里的 KV 是中间激活，权重是模型参数，采样得到的文字是输出。三者不能混算。缓存节省了重复运行历史位置的代价，新 Q 仍需访问可见的历史 KV。

## 2　从张量形状推导显存

### 2.1 从 config.json 找出关键字段

下面摘录 Qwen2.5-7B-Instruct 的相关字段。实际运行时还要确认引擎使用的 KV 精度，模型配置里的权重精度并不能单独确定 KV 精度。

```json
{
  "hidden_size": 3584,
  "num_attention_heads": 28,
  "num_key_value_heads": 4,
  "num_hidden_layers": 28,
  "torch_dtype": "bfloat16"
}
```

### 2.2 从单层展开到整个模型

在逻辑布局中，一层单请求的 K 和 V 各为 `[T, H_kv, D]`。物理内存可以分页、重排，元素总数不变。

| 记号 | 含义 | 本例 |
| --- | --- | ---: |
| L | 使用这类 KV 的层数 | 28 |
| H_q | Query 头数 | 28 |
| H_kv | KV 头数 | 4 |
| D | 每头维度 | 3584 ÷ 28 = 128 |
| s | 每个 KV 元素字节数 | BF16 为 2 |
| T | 已缓存的位置数 | 随请求增长 |

公式的第一个 2 来自 K 和 V 两份张量，最后的 2 来自 BF16 精度。优先读取模型显式给出的 head_dim，本例才用 hidden_size / num_attention_heads 求它。

$$
m=2 L H_{kv} D s,\qquad M_{logical}=m\sum_i T_i.
$$

1. 单层单 token 的 K 有 4 × 128 = 512 个元素，BF16 占 1024 B。
2. 加上 V，单层共 2048 B。
3. 乘 28 层得到 57,344 B，即 **56 KiB/token**。

| 每条已缓存长度 | 单条 KV | 32 条独立 KV |
| ---: | ---: | ---: |
| 1,024 | 56 MiB | 1.75 GiB |
| 4,096 | 224 MiB | 7 GiB |
| 8,192 | 448 MiB | 14 GiB |
| 16,384 | 896 MiB | 28 GiB |
| 32,768 | 1.75 GiB | 56 GiB |

### 2.3 手算后用 Python 复核

```python
def kv_gib(lengths, layers=28, kv_heads=4, head_dim=128, element_bytes=2):
    """计算单卡各请求独立保存时的逻辑 KV 大小，单位为 GiB。"""
    per_token = 2 * layers * kv_heads * head_dim * element_bytes
    return per_token * sum(lengths) / 2**30

assert kv_gib([8192] * 32) == 14
assert kv_gib([4096, 2048, 2048]) == 0.4375
```

第二行断言说明，长度不同的请求要把各自长度相加。三条请求的有效长度一共 8192，若按最长的 4096 乘以 3，会高估 50%。

### 2.4 输入和输出都占空间

预算时可用输入长度加最大输出长度做保守估算。4096 输入加 1024 输出，每条约 280 MiB。实际快照看已处理位置数。即使配置了 32K 的最大长度，短请求也会按需获得块。多卡要看本卡层数与本卡 KV 头数，头复制会影响结果。滑动窗口、混合层、MLA 和量化附加数据要另算。

## 3　从 GQA 看哪些字节可以省

固定 28 个 Q 头，其余结构相同。下面的 MHA 和 MQA 为假想对照。

| 架构 | KV 头 | 一组 KV 服务的 Q 头数 | 每 token | 8192 token |
| --- | ---: | ---: | ---: | ---: |
| MHA | 28 | 1 | 392 KiB | 3136 MiB |
| GQA | 4 | 7 | 56 KiB | 448 MiB |
| MQA | 1 | 28 | 14 KiB | 112 MiB |

GQA 下，Q0～Q6 共用 KV0，Q7～Q13 共用 KV1，Q14～Q20 共用 KV2，Q21～Q27 共用 KV3。每个 Q 向量各算一次注意力分布。同一组 Q 看到相同的 K、V，仍可关注不同的历史位置。相对 MHA，本例 KV 减少 6/7，约 85.7%。模型权重、总显存、耗时不会按这个比例缩小。头数由模型结构和权重决定。

## 4　长上下文为什么又占空间又变慢

- **容量。** T 翻倍，普通 KV 的逻辑大小翻倍。
- **Prefill。** 因果全注意力有 T(T+1)/2 个可见位置对。T 翻倍，注意力计算约四倍。投影和 MLP 等随长度近似线性增长，整体耗时需实测。
- **Decode。** 每一步每个新 Q 访问约 T 个历史位置。8K 上下文的一条序列有 448 MiB 历史 KV，32K 达 1.75 GiB。这是数据规模，实际 HBM 流量还取决于内核、缓存和复用。上下文越长，越应关注 TPOT、带宽和并发。
- **调度。** 长请求持续占用块，空间不足时可能排队或触发抢占。V1 默认重算被抢占请求丢失的进度。Chunked Prefill 把大输入拆到多轮调度，能缓和长 Prefill 对 Decode 的阻塞，完成后仍需保存完整历史 KV。

### 从张量形状看时间复杂度

| 阶段 | 单头 Q 的形状 | 历史及当前位置的 K 转置形状 | 注意力分数形状 | 主要计算量 |
| --- | --- | --- | --- | --- |
| 完整 Prefill | $T\times D$ | $D\times T$ | $T\times T$ | $O(T^2D)$ |
| 单步 Decode | $1\times D$ | $D\times T$ | $1\times T$ | $O(TD)$ |

上表列出数学上的矩阵形状。FlashAttention 采用分块计算，能减少中间结果的显存读写，无需将完整分数矩阵写回 HBM。全注意力仍需处理相应的可见位置对。

**快速判断。** 从 8K 增加到 32K，KV 容量变为 4 倍，单步 Decode 的可见长度变为 4 倍，完整 Prefill 的注意力位置对约为 16 倍。用这三个比例解释趋势，再用 Benchmark 测真实的 TTFT 和 TPOT。

## 5　用块数估算容量

设一个 Block 有 B=16 个 token 槽。按各层合计，一个物理块对应的 KV 数据是 16 × 56 KiB = 896 KiB。逻辑块在请求内按顺序编号，Block Table 将它们映射到可不连续的物理块。

$$
N_i=\lceil T_i/B\rceil,\qquad M_{blocks}=N_{unique}\,B\,m.
$$

无共享时，逐条向上取整再求和。共享时，统计全部请求引用的不同物理块。忽略特殊保留块、预分配与元数据。

| 已存 token | 块数 | 空槽 | 占用 |
| ---: | ---: | ---: | ---: |
| 31 | 2 | 1 | 1.75 MiB |
| 32 | 2 | 0 | 1.75 MiB |
| 33 | 3 | 15 | 2.625 MiB |
| 48 | 3 | 0 | 2.625 MiB |

第 33 个 token 触发新块，15 个空槽对应 840 KiB。小块通常减小尾部浪费、提高前缀复用粒度，也会增加块表和管理成本。选择时要测后端性能。

**面试计算。** 假设已经扣完权重、激活峰值、运行时、图捕获、工作区和保留空间，可用于数据块的池恰好为 20 GiB。8192 个 token 每条需 512 块，理论上限为 floor(20480/448) = 45 条。如果还留出 2048 个生成位置，每条按 560 MiB 预算，只能容纳 36 条。实际吞吐还取决于调度、算力和延迟目标。

部署时先用模型参数量 × 权重字节数估权重，再查看启动日志给出的 GPU KV cache 容量。gpu_memory_utilization 覆盖实例整体预算。nvidia-smi 看到进程已分配显存，池内有多少块可分配要看 vLLM 指标。

## 6　跨请求复用的条件

### 6.1 同一请求和不同请求各自复用什么？

| 机制 | 复用范围 | 省下的工作 | 直接改善的阶段 |
| --- | --- | --- | --- |
| 普通 KV Cache | 同一序列的后续步骤 | 再次前向计算历史位置 | Decode |
| Automatic Prefix Caching（APC） | 具有共同前缀的多个请求 | 重新计算已有前缀 | Prefill |

### 6.2 只有开头连续一致的完整块可以复用

同一篇论文的两次问答，共有 4096 个文档 token 和各自不同的 128 个提问 token。第一次完成文档计算，第二次请求到同一个缓存池时可以直接引用完整的前缀块。新问题的 Q 仍要看文档的 KV。

为了直观，把块大小临时改成 4。表中每个字母代表一个 token，假设 A 的完整块均可用，比较 B、C、D 相对 A 的复用量。

| 请求 | 第 1 块 | 第 2 块 | 第 3 块 | 可复用 |
| --- | --- | --- | --- | ---: |
| A | ABCD | EFGH | IJ | 首次 0 |
| B | ABCD | EFGH | XY | 8 |
| C | ABCD | EFGX | IJ | 4 |
| D | ZBCD | EFGH | IJ | 0 |

C 虽然前 7 个 token 相同，但只能复用完整的第一块。D 的第二块文字相同，历史却变了。V1 通过父块哈希、当前块 token IDs 和额外上下文信息标识块。把稳定且语义上适合前置的模板、文档放前面，把频繁变化的字段放后面。聊天模板、空白、适配器、路由到不同实例和缓存淘汰都会影响命中。

设公共前缀 P，当前输入 T。在本例 V1 常规生成路径中，若块都还在，最大复用为

$$
H=B\left\lfloor\frac{\min(P,T-1)}{B}\right\rfloor.
$$

最后位置要计算 logits。完全重复 4096 个 token 时，B=16 最多命中 4080。若后面另有 128 个新 token，前 4096 个可全部命中。

### 6.3 32 个用户同时阅读同一篇文档

**同时驻留与先后到达要分开看。**

- 32 条各 4224 个位置同时驻留、尚未增加输出时，独立保存要 32 × 264 = 8448 块，共 7392 MiB。
- 已经有可复用的文档且共享成功，只需 256 + 32 × 8 = 512 块，共 448 MiB，省 6944 MiB。若多个请求同时冷启动，未必能达到这个理想值。
- 先后到达时，即使没有两条请求同时驻留，也可能省下第二次的 Prefill。引用计数归零的完整块能进入空闲队列，内容在被淘汰前仍可命中。新请求命中时会重新增加引用计数。回收空闲缓存块与抢占运行中的请求是两种不同操作。

### 6.4 两个请求怎样共享、释放和回收一块显存？

假设请求 A 使用物理块 7、2、13，前两块是完整的公共文档。请求 B 读相同文档，问题部分放入物理块 5。为方便观察，假定两个问题都恰好各占一个完整块，且中间没有发生淘汰。

| 时刻 | A 的块表 | B 的块表 | 块 7、2 各自的引用计数 | 不可分配的物理块数 |
| --- | --- | --- | ---: | ---: |
| A 完成 Prefill | 7、2、13 | — | 1 | 3 |
| B 复用前两块 | 7、2、13 | 7、2、5 | 2 | 4 |
| A 结束 | — | 7、2、5 | 1 | 3 |
| B 结束 | — | — | 0 | 0 |

两个请求的块表一共有 6 个条目，物理上只占 4 个不同的块。A 结束时，13 号块可回收，7 和 2 仍供 B 使用。B 结束后，7 和 2 进入空闲队列。后续请求能否命中，取决于它们是否仍保有有效缓存。

```mermaid
flowchart TD
    A["调度新请求"] --> B{"完整前缀块命中？"}
    B -->|是| C["增加引用，若在空闲队列则移出"]
    B -->|否| D["为未命中的位置申请空间"]
    C --> D
    D --> E["计算剩余输入并生成输出"]
    E --> F["请求结束，逐块减少引用计数"]
    F --> G{"该块还有引用？"}
    G -->|有| H["其他请求继续使用"]
    G -->|无| I["放回空闲队列"]
    I --> J{"块被再次使用"}
    J -->|相同前缀命中| C
    J -->|分给其他内容| K["淘汰旧索引并覆盖数据"]
```

**Eviction 与 Preemption。** Eviction 会清除可回收块的旧缓存索引，潜在代价是以后的请求要重新 Prefill。Preemption 则暂停运行中的请求并释放其资源，恢复执行时可能需要重算。前者常见于正常的缓存更新，后者频繁出现时应检查容量与调度压力。

## 7　命中率和 TTFT 怎么解读

按客户端口径，首个 token 耗时可近似拆为请求传输和预处理、排队、未命中部分的 Prefill、采样和首包返回。真实阶段可能有重叠。缓存直接省去的是前缀重复计算。举例，若其余耗时固定为 100 ms，Prefill 从 200 ms 降到 20 ms，TTFT 从 300 ms 降到 120 ms，下降 60%。高并发时排队本身也可能变化。

即使命中 4096/4224，后缀仍有 128 × 4096 + 128 × 129 / 2 = 532,544 个可见位置对（每个查询头每层），远多于单独 128 个位置的 8256 对。生成时也仍需读历史，长回答的端到端时间可能主要由 Decode 决定。

### 7.1 服务端监控指标

| /metrics 里的指标 | 判断方法 |
| --- | --- |
| vllm:kv_cache_usage_perc | 1 − 空闲块 / 可用总块，0.8 即 80%，V1 源码扣除 null block |
| vllm:prefix_cache_hits_total | 累计命中 token 数 |
| vllm:prefix_cache_queries_total | 累计参与查询的 token 数 |
| vllm:time_to_first_token_seconds | 服务端 TTFT 直方图 |
| vllm:request_queue_time_seconds | 排队直方图 |
| vllm:request_prefill_time_seconds | Prefill 阶段直方图，可能包含调度间隔 |
| vllm:num_requests_running / vllm:num_requests_waiting | 执行中和等待的请求量 |
| vllm:num_preemptions_total | 累计抢占次数，重点看增量 |

同一窗口、相同模型和相同测试流量，命中率取 Δhits / Δqueries，查询数为零时无定义。跨实例先分别求计数器增量再求和，服务重启时处理计数器重置。Prometheus 单模型示例如下。

```promql
sum(rate(vllm:prefix_cache_hits_total[5m]))
/
sum(rate(vllm:prefix_cache_queries_total[5m]))
```

```promql
histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

P95 不能直接相加或相减来推导某个阶段的耗时。前缀命中高但 TTFT 仍高时看等待队列、剩余输入长度和并发。使用率持续接近 1 且出现抢占时，优先减少同时运行的序列数、限制过长输入输出或在显存允许时扩大 KV 池。权重量化释放空间，KV 量化直接降低每个元素的字节数，两者均需检查精度和硬件支持。

### 7.2 用监控数据定位问题

下面是诊断练习，数值仅用于说明分析方法。

| 观察到的现象 | 优先验证 | 可以做的对照实验 |
| --- | --- | --- |
| KV 使用率 99%，等待队列增长，抢占数持续上升 | 活跃请求长度和输出预算是否超出可用块数 | 固定长度分布，降低 `max_num_seqs`，比较抢占增量、P95 和吞吐 |
| 命中率 92%，同一请求的 TTFT 1500 ms，其中排队 1300 ms | 排队占主导，检查到达速率和每轮调度预算 | 降低到达速率，观察队列和 TTFT 是否同时下降 |
| 同一文档重复询问，命中率只有 5% | 对比两次请求开头的 token ID、模板、路由实例和淘汰情况 | 固定同一实例，把可移动的时间戳等动态字段放在文档之后 |
| 使用率很低，进程仍占用大量显存 | 引擎已分配 KV 池 | 对照请求开始前、运行中、完成后的池内使用率 |

### 7.3 不同优化手段能省下什么？

| 方法 | 主要作用 | 限制和代价 |
| --- | --- | --- |
| GQA / MQA | 减少 KV 头数 | 依赖模型结构和权重 |
| KV Cache 量化 | 减少每个 KV 元素的字节数 | 需要验证精度、缩放参数和后端支持 |
| 权重量化 | 降低模型权重显存，为 KV 池腾出空间 | KV 精度由引擎另行决定 |
| PagedAttention | 按块分配，控制碎片，支持共享 | 块表、尾块空槽和管理成本 |
| APC | 复用一致前缀的完整块 | 受输入顺序、实例路由和缓存容量影响 |
| Sliding Window | 限制部分层保留的历史长度 | 需要模型支持，改变可见范围 |
| Tensor Parallel | 在多卡之间划分部分权重和 KV | 可能复制 KV 头，存在跨卡通信开销 |
| KV Offloading | 将部分 KV 放到其他存储层 | 需要考虑传输延迟和带宽 |
| 限长与并发控制 | 减少活跃 token 总数 | 可能增加排队或限制可处理的任务 |

例如，在 8K、32 条独立序列的例子中，BF16 KV 共 14 GiB。改成每元素 1 字节的 FP8 KV 后，理论数据量为 7 GiB，另计量化相关数据。若只改变权重精度且 KV 仍用 BF16，相同序列的 KV 仍需 14 GiB。

## 8　配套实验

### 8.1 离线计算容量

使用 Python 3.9+。计算功能只需标准库，在线实验需要独占的 vLLM v0.11.0 V1 测试服务。将文末附录的代码保存为 `day18_kv.py`，或直接使用配套脚本。

```bash
python3 day18_kv.py
python3 day18_kv.py --prefix 0 --suffix 8192 --kv-heads 28
python3 day18_kv.py --prefix 0 --suffix 8192 --kv-heads 4
python3 day18_kv.py --prefix 0 --suffix 33 --requests 1
python3 day18_kv.py --prefix 4096 --suffix 0
```

### 8.2 在线对比开启和关闭 APC

在支持 BF16 且显存足够的单卡上运行。若模型下载在本地，启动和客户端的模型名需一致。按机器空闲情况调整显存预算。

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --block-size 16 --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching
```

另开终端运行。

```bash
python3 day18_kv.py --bench --rounds 20
curl -s http://127.0.0.1:8000/metrics | grep -E '^vllm:(kv_cache_usage_perc|prefix_cache_(hits|queries)_total|num_preemptions_total|num_requests_waiting)'
```

重新启动测试服务，只把 --enable-prefix-caching 换为 --no-enable-prefix-caching，使用相同的脚本参数作为对照。若服务未重启又要重测，换 --seed 19 以免上轮数据命中。脚本的模型结构、块大小和池大小参数只修改容量估算，不会重配服务。

脚本先做 3 次无关预热。每轮使用全新的合成 token ID 前缀，先后发送两条长度相同、后缀从第一个位置就不同的请求。固定生成 8 个 token，完整读完流。每次仅一条在途，主要验证前缀命中和首包时间，无法测出 32 路驻留峰值。合成输入仅用于性能测试。客户端用首个非空文本近似 TTFT，服务端另看直方图。20 轮可看趋势，正式比较 P95 应增加样本并重复测试。

| 预期观察 | 首次 | 第二次 | 合并 |
| --- | ---: | ---: | ---: |
| APC 开启、前缀完整保留 | 0/4224 | 4096/4224 | 4096/8448 |
| 理论命中比例 | 0% | 96.97% | 48.48% |

关闭时可能没有前缀查询增量。空闲时使用率可能回到 0。若要看峰值，在持续并发负载期间采样。记录每组客户端 P50/P95、查询和命中增量、抢占增量。对比开关两组的首次与第二次延迟变化，判断是否有预热或排队干扰。

### 8.3 实验记录表

填写模型路径、GPU 型号、vLLM 版本、输入长度、输出长度、块大小和随机种子。表中客户端耗时单位为 ms，当前保留空白供实测填写。

| APC | 请求组 | 客户端 P50 | 客户端 P95 | 与首次相比的变化 |
| --- | --- | ---: | ---: | ---: |
| 关闭 | 首次 | 待测 | 待测 | — |
| 关闭 | 第二次 | 待测 | 待测 | 待算 |
| 开启 | 首次 | 待测 | 待测 | — |
| 开启 | 第二次 | 待测 | 待测 | 待算 |

脚本汇总的服务端指标对应每次完整实验。下面按开关分组，避免把两次请求合并统计的命中率错填到第二次请求一栏。

| APC | Δ命中 token | Δ查询 token | 总命中率 | 平均服务端 TTFT | Δ抢占次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 待测 | 待测 | 分母为零时填 N/A | 待测 | 待测 |
| 开启 | 待测 | 待测 | 待算 | 待测 | 待测 |

默认 20 轮、每轮两个请求且无其他流量时，理想情况下开缓存的查询增量为 168,960，命中增量为 81,920。若差距明显，先检查是否混入其他流量、是否重用了上一轮前缀，以及指标是否已刷新。

## 9　复习和源码路线

### 9.1 面试自测

1. 单条 8192 个位置、32 路独立驻留需要多少？答案为 14 GiB，仅计 KV。
2. 4095 个共同前缀 token，后面有新问题，块大小为 16，最多命中多少？4080 个。
3. 请求结束，池内使用率为 0，下一条还能命中吗？可以，只要空闲块内容和索引仍有效。
4. 让 28 个 Q 头共用 4 个 KV 头，能否把总推理耗时除以 7？不能。缩小的是 KV 张量，模型其他计算和排队依旧存在。

5. 为什么 33 个位置会占 2.625 MiB？每块 16 个槽，要向上取整到 3 块，每块 896 KiB。
6. 20 GiB 的 KV 池支持多少条 8K 输入、2K 输出的请求？每条预算 560 MiB，理论上限 36 条。
7. 为什么高命中率可能伴随高 TTFT？排队、未命中后缀对长前缀的注意力以及网络都要时间。
8. 怎样证明 APC 对实际服务有帮助？固定模型、长度和流量，对比开关两组的命中率、TTFT 分布、抢占和吞吐，同时区分冷请求与热请求。

### 9.2 源码阅读顺序与参考资料

建议按 4 小时分配，先用 45 分钟手算，再用 45 分钟画两条请求的块表，用 60 分钟读源码，用 75 分钟做实验，最后用 15 分钟复述结论。

- [Qwen 模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) 与 [GQA 论文](https://arxiv.org/abs/2305.13245)
- [vLLM V1 前缀缓存设计](https://docs.vllm.ai/en/v0.11.0/design/prefix_caching.html) 与 [APC 适用条件](https://docs.vllm.ai/en/v0.11.0/features/automatic_prefix_caching.html)
- [KVCacheManager](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/core/kv_cache_manager.html) 关注 get_computed_blocks、allocate_slots、free
- [BlockPool](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/core/block_pool.html) 关注 touch、get_new_blocks、free_blocks、get_usage
- [指标定义](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/metrics/loggers.html) 与 [抢占、分块 Prefill](https://docs.vllm.ai/en/v0.11.0/configuration/optimization.html)


## 附录　完整实验脚本

以下代码与配套脚本一致。保留这份 Markdown 就能重建实验。容量计算可在 CPU 上运行。在线测试默认请求本机 8000 端口的 vLLM 服务。

```python
"""Day 18 | 单卡、全注意力、各层结构相同的 KV 容量估算和 vLLM V1 前缀实验。
Python 3.9+，仅用标准库。默认只计算容量。在线实验使用本机独占的测试服务。
"""
import argparse
from math import ceil
import json
import random
import statistics
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def capacity(a):
    unit = 2 * a.layers * a.kv_heads * a.head_dim * a.element_bytes
    n = a.prefix + a.suffix
    blocks = ceil(n / a.block)
    shared = min(a.prefix, n - 1) // a.block
    block_bytes = a.block * unit
    pool = int(a.pool_gib * 2**30) // block_bytes  # 假设给定的池已扣除保留块
    before = blocks * a.requests
    after = shared + (blocks - shared) * a.requests
    print(f"每 token {unit:,} B = {unit/1024:g} KiB，每块 {block_bytes/1024:g} KiB")
    print(f"每条 {n} token，逻辑 KV {n*unit/2**20:g} MiB，"
          f"分配 {blocks} 块，尾块空余 {blocks*a.block-n} 个位置")
    print(f"{a.requests} 条同时驻留，独立存放 {before} 块 / {before*block_bytes/2**20:g} MiB")
    print(f"理想共享前 {shared} 块后 {after} 块 / {after*block_bytes/2**20:g} MiB")
    print(f"可用池 {a.pool_gib:g} GiB，独立存放时理论上限 {pool//blocks} 条"
          "（当前长度快照，未留生成空间）")
    print(f"热请求可命中上限 {shared*a.block}/{n} = {shared*a.block/n:.2%}")


def metrics(base):
    with urlopen(base + '/metrics', timeout=10) as r:
        lines = r.read().decode().splitlines()
    values = {}
    for line in lines:
        if not line.startswith('vllm:'):
            continue
        key = line.split('{', 1)[0].split()[0][5:]
        if key in ('prefix_cache_hits_total', 'prefix_cache_queries_total',
                   'num_preemptions_total', 'time_to_first_token_seconds_count',
                   'time_to_first_token_seconds_sum'):
            values[key] = values.get(key, 0.0) + float(line.split()[-1])
    return values


def first_text(base, model, ids):
    body = dict(model=model, prompt=ids, add_special_tokens=False, stream=True,
                max_tokens=8, temperature=0, ignore_eos=True)
    req = Request(base + '/v1/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    start = time.perf_counter()
    latency = None
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            obj = json.loads(data)
            if 'error' in obj:
                raise RuntimeError(str(obj['error']))
            if latency is None and any(c.get('text') for c in obj.get('choices', [])):
                latency = (time.perf_counter() - start) * 1000
    if latency is None:
        raise RuntimeError('没有收到非空文本，请检查服务和模型。')
    return latency


def benchmark(a):
    base = a.url.rstrip('/')
    rng = random.Random(a.seed)
    def ids(n):
        # 为 Qwen2.5 合成普通词表 ID，避免文本分词边界变化。
        return [rng.randrange(1000, 20000) for _ in range(n)]
    print("请使用独占测试服务。每次重跑请换 seed 或重启服务。")
    for _ in range(3):
        first_text(base, a.model, ids(a.prefix + a.suffix))
    time.sleep(1)
    before = metrics(base)
    cold, warm = [], []
    for i in range(a.rounds):
        prefix = ids(a.prefix)
        left, right = ids(a.suffix), ids(a.suffix)
        left[0], right[0] = 20001, 20002
        cold.append(first_text(base, a.model, prefix + left))
        warm.append(first_text(base, a.model, prefix + right))
        print(f"{i+1:3}  首次 {cold[-1]:8.2f} ms  复用候选 {warm[-1]:8.2f} ms")
    print("客户端首个非空文本耗时，包含网络、序列化后的传输和流式缓冲")
    for label, obs in [('首次', cold), ('复用候选', warm)]:
        p95 = sorted(obs)[ceil(len(obs)*.95)-1]
        print(f"{label}  P50 {statistics.median(obs):.2f} ms，P95 {p95:.2f} ms")
    time.sleep(1)
    after = metrics(base)
    def delta(name):
        return after.get(name, 0) - before.get(name, 0)
    hits, queries = delta('prefix_cache_hits_total'), delta('prefix_cache_queries_total')
    if queries > 0:
        print(f"服务端两组混合的命中比例 {hits:g}/{queries:g} = {hits/queries:.2%}")
        if queries != 2*a.rounds*(a.prefix+a.suffix):
            print("查询总数偏离预期，请检查其他流量、抢占或指标刷新延迟。")
    else:
        print("查询增量为零或未暴露，命中率无定义。请检查 APC 开关和 /metrics。")
    count = delta('time_to_first_token_seconds_count')
    if count:
        print(f"服务端两组混合的平均 TTFT {1000*delta('time_to_first_token_seconds_sum')/count:.2f} ms，共 {count:g} 次")
    if 'num_preemptions_total' in after:
        print(f"抢占增量 {delta('num_preemptions_total'):g}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name, value in [('layers', 28), ('kv-heads', 4), ('head-dim', 128),
                        ('element-bytes', 2), ('block', 16), ('requests', 32),
                        ('prefix', 4096), ('suffix', 128), ('rounds', 20)]:
        p.add_argument('--'+name, type=int, default=value, help=f'默认 {value}')
    p.add_argument('--pool-gib', type=float, default=20)
    p.add_argument('--bench', action='store_true', help='运行在线实验')
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--seed', type=int, default=18)
    a = p.parse_args()
    if min(a.layers, a.kv_heads, a.head_dim, a.element_bytes, a.block,
           a.requests, a.rounds, a.pool_gib) <= 0 or min(a.prefix,a.suffix)<0 or a.prefix+a.suffix==0:
        p.error('尺寸、请求数、轮数和池大小需为正，前缀及后缀非负且总长度为正。')
    if a.bench and not a.suffix:
        p.error('在线实验需要至少 1 个后缀 token。')
    capacity(a)
    if a.bench:
        try:
            benchmark(a)
        except HTTPError as exc:
            p.exit(1, f'HTTP {exc.code} {exc.read().decode(errors="replace")[:600]}\n')
        except (OSError, ValueError, RuntimeError) as exc:
            p.exit(1, f'实验失败，请检查服务和 /metrics。{exc}\n')
```
