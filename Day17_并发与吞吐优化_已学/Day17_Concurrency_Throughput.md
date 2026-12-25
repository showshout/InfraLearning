# Day 17 ｜大模型推理的并发与吞吐优化

**今天的任务**　给一套固定的模型、GPU 和请求长度，找出满足延迟要求时吞吐最高的并发档位，并用监控数据解释再加并发会发生什么。

沿用 vLLM v0.11.0 V1。默认讨论单卡、每个请求生成一条序列、无推测解码的稠密自回归模型。下文性能数字均为教学假设，显存数字是按给定模型结构计算的理论值。实验请记录自己的实测结果。

## 1　把一次推理分成三个观察层次

想象你在实验室部署了一个模型。32 个同学同时发出提问，服务端收到了全部请求。某个时刻，8 个在等，24 个在运行。这一轮其中 20 个要继续生成，另外 4 个在处理输入。

| 观察位置 | 需要回答的问题 | 本例 |
|---|---|---|
| 客户端 | 发出后还没结束的请求有几个 | 32 个在途请求 |
| 引擎 | 有几个正在运行，有几个在等待 | 24 个 Running，8 个 Waiting |
| 单次调度 | 这一轮实际推进了几条序列 | 假设 24 条全部推进 |
| 模型计算 | 这一轮新增计算多少个 token 位置 | 20 × 1 + 4 × 128 = 532 |

上表假设每段 Prefill 分到 128 个 token。若四段都没有处理完各自的输入，这一轮只有 20 个普通 Decode 请求各发出一个新 token。**532 是新计算的位置数，20 是本轮生成的输出 token 数。** 已有历史 KV 虽然会被读取，也不按历史长度重复计入本轮的新 token 预算。

实际客户端、网络和引擎之间还有传输、分词和返回过程，客户端在途数与服务端两个队列之和可能不同。Running 也未必等于这一轮实际被调度的序列数。

### 1.1　把参数放回正确的位置

| 参数 | 设置位置 | 控制什么 |
|---|---|---|
| `--num-prompts` | 压测端 | 整场实验的总请求数 |
| `--request-rate` | 压测端 | 计划每秒发起多少个请求，单位 req/s |
| `--max-concurrency` | 压测端 | 同时在途的请求上限 |
| `--max-num-seqs` | 服务端 | 每次迭代最多处理的序列数 |
| `--max-num-batched-tokens` | 服务端 | 每次迭代允许新处理的 token 总预算 |
| `--max-model-len` | 服务端 | 单条序列支持的总长度上限，包含输入和输出 |
| `--gpu-memory-utilization` | 服务端 | 实例规划显存预算时使用的比例，不代表 GPU 计算繁忙度 |

举例，若单轮上限为 32 条序列、预算为 512 个 token，20 个 Decode 先用掉 20 个，还剩 492 个位置。新请求有 900 个输入 token，这轮最多给它处理 492 个，还剩 408 个等后续迭代。若序列名额已经满了，即使有 token 预算也未必能接纳新请求。

这就把 Day 15 的 Continuous Batching 与 Day 16 的 TTFT 连起来了。一次迭代后，已完成的序列退出，等待的请求可能入场，每轮的序列数和 token 数都可能变化。连续批处理允许在迭代边界补入请求，无需等整批全部结束。

## 2　为什么增加并发能提高吞吐

### 2.1　从一个线性层看权重复用

假设某层计算 Y = XW，权重 W 的形状为 [4096, 4096]，用 BF16 存储，占 4096 × 4096 × 2 B = 32 MiB。

- 一条序列做 Decode 时，X 的形状是 [1, 4096]。线性层用这份权重处理一行。
- 16 条序列一起 Decode 时，X 变成 [16, 4096]。矩阵乘 kernel 可以让多行输入复用同一块权重。
- 理想化地只计一次读取权重，每个输出行分摊的权重流量从 32 MiB 降到 2 MiB。实际还会有重复加载、激活读写、缓存和分块的影响。权重常驻显存，复用讨论的是 GPU 内部从显存读取数据的成本。

计算量约为 2 × B × 4096² FLOPs。只考虑 BF16 权重的一次读取，计算强度约为 B FLOP/B。这个简化模型解释了 Day 9 的 Memory Bound 和 Compute Bound 为什么会随 batch 变化。随着 B 增大，线性层能够在相近的权重读取量上做更多计算，而 Attention 还需要访问各条序列的历史 KV。

### 2.2　同一个例子看系统和用户

假设只有 Decode，每条序列每轮出一个 token，所有序列每轮都参与，忽略网络和排队。此时

- 整机输出吞吐 ≈ 每轮生成 token 数 ÷ 每轮秒数。
- 每个用户的生成速度 ≈ 1 ÷ 每轮秒数。
- 多轮不等长时，整体吞吐应按总产出除以总时间计算。

| Decode 序列数 | 每轮耗时 | 整机输出 token/s | 单用户 token/s |
|---:|---:|---:|---:|
| 1 | 10 ms | 100 | 100 |
| 8 | 16 ms | 500 | 62.5 |
| 16 | 24 ms | 666.7 | 41.7 |
| 32 | 46 ms | 695.7 | 21.7 |

从 1 加到 8，单步时间只增加了 60%，每轮产出变为 8 倍，整机吞吐变为 5 倍。再从 16 加到 32，整机吞吐只增加约 4.3%，单用户速度接近减半。**当每轮产出翻倍而时间也接近翻倍时，吞吐接近平台。**

在线服务还要花时间做 Prefill。有些请求会结束，另一些可能暂时没有获得调度。不能直接拿客户端并发数除以 P95 TPOT 预测线上吞吐。

### 2.3　为什么收益会递减

对相同上下文长度，假设每轮权重读取量近似为 W，每条序列需要读取 K 字节历史 KV，有效带宽为 BW。在简化的带宽受限模型中，

$$
t_{step} \approx \frac{W+BK}{BW}, \qquad
R_{out} \approx \frac{BW}{W/B+K}.
$$

增加 B 能够摊薄 W/B。对于上下文彼此独立的请求，K 不会跟着除以 B。长上下文会增大 K，导致吞吐更早进入平台。这个模型忽略了计算耗时、通信、缓存命中、调度与其他读写，只用于解释趋势。

## 3　并发对 TTFT、TPOT 和 E2EL 的影响

### 3.1　首 token 到底在等什么

把客户端从发起到收到首个有效输出的时间拆成几个可能的部分。

1. 请求发送、服务端解析、分词和跨进程传递。
2. 引擎等待调度，可能受序列上限、token 预算和 KV 可用块影响。
3. 处理输入。长输入被分块时，分块之间还可能等待。
4. 从最后一个输入位置的 logits 采样第一个 token，解码文本并送回客户端。

普通生成流程通常可从最后一段 Prefill 的结果采出首 token。计时不能机械地再加一整次 Decode。各环节可能重叠，客户端 TTFT 与服务端单个计时器的边界也不同。

假设低并发下前后处理合计 10 ms，排队 5 ms，处理输入到采样耗时 85 ms，TTFT 为 100 ms。高并发时如果只有排队变成 405 ms，TTFT 就变为 500 ms。此时先查等待原因，优化单个 Prefill kernel 的收益可能有限。

### 3.2　输出阶段为什么也会变慢

普通 Decode 每轮需要读取历史 KV、运行模型并采样。批次变大、上下文变长，或同轮插入很长的 Prefill，都可能拉长下一次出 token 的时间。一次明显卡顿容易被整条请求的平均值掩盖。

| 指标 | 统计对象 | 主要用途 |
|---|---|---|
| TTFT | 每条请求从发出到首个有效输出 | 判断开头等待 |
| ITL | 相邻输出 token 的时间间隔 | 发现中途卡顿，注意流式合并发送的影响 |
| TPOT | 每条请求首 token 后平均每个 token 的耗时 | 判断持续生成速度 |
| E2EL | 每条请求的端到端时间 | 判断完整任务耗时 |

对输出 N > 1 的同一条请求，按常用客户端定义，

$$
TPOT = \frac{E2EL-TTFT}{N-1}.
$$

若 TTFT 为 300 ms，TPOT 为 20 ms，生成 128 个 token，则 E2EL = 300 + 127 × 20 = 2840 ms。此时把 TTFT 降低 100 ms，整条请求节省 100 ms。把 TPOT 降低 2 ms，整条请求节省 254 ms。如果只输出 8 个 token，同样的 TPOT 优化只能节省 14 ms。

**不要把不同指标的 P95 直接相加。** 首 token 最慢的请求和生成阶段最慢的请求可能不同。需要 P95 E2EL 就直接统计每条请求的 E2EL 分布。

### 3.3　到达率、在途数与吞吐

稳态下同一个测量边界内，Little 定律给出平均在途请求数 L = 完成速率 λ × 平均停留时间 W。例如平均有 32 个在途请求，平均 E2EL 为 4 秒，则约完成 8 req/s。如果平均每个成功请求输出 128 个 token 且没有失败，输出吞吐约为 1024 token/s。

- 固定并发测试中，完成一个立刻补一个。到达速率会随服务变慢而降低。固定并发下排队有上限。
- 固定到达率测试中，若长期到达 12 req/s、系统只能完成 8 req/s，且没有拒绝、超时和限流，积压每秒约增加 4 个请求。此时没有稳定队长，不能套用稳态平均值预测等待时间。
- 压测的并发上限只在持续补满时接近平均在途数。开始、收尾阶段及客户端过慢都会引入偏差。

## 4　分清三种瓶颈

### 4.1　GPU 在忙，忙得是否高效

`nvidia-smi` 的 GPU-Util 反映采样窗口里至少有一个 GPU kernel 正在执行的时间比例。一个 kernel 只占用部分 SM，也可能让这段时间被算作繁忙。因此 GPU-Util 接近 100% 时，仍有可能通过扩大 batch 或改善访存提高吞吐。

| 想知道什么 | 从哪里看 | 能推断到哪一步 |
|---|---|---|
| GPU 是否经常在执行 kernel | nvidia-smi 的 utilization.gpu | 粗看时间上忙不忙 |
| GPU 显存分配了多少 | nvidia-smi 的 memory.used | 包含权重、KV 池、工作区和其他进程等 |
| GPU 在等哪段 CPU 工作 | Nsight Systems 的 CPU / CUDA 时间线 | 对照调度、拷贝、同步和 kernel 空档 |
| 关键 kernel 是否接近算力或带宽上限 | Nsight Compute 的 Speed of Light、Roofline 和 Memory Workload Analysis | 分析代表性 kernel 的执行特征 |

注意 utilization.memory 反映显存读写活动的时间比例。判断用了多少 GB/s 或达到峰值带宽的百分之几需要额外的硬件计数器。做性能分析时另跑一次采样，避免用 profiler 干扰下的结果作为正式基线。

### 4.2　CPU 调度开销

回忆 Day 13。API Server 处理 HTTP、分词和流式返回。Engine Core 的 Scheduler 选请求、分配 token 预算、管理 KV 块。Worker 和 Model Runner 组织输入、提交 GPU 工作。请求越多，每秒要处理的状态更新、进程间消息和输出事件也越多。

假设每轮 GPU 工作需要 4 ms，关键路径上还有 1 ms 无法重叠的 CPU 工作，总计 5 ms。把这 1 ms 降到 0.5 ms，同样的工作量下吞吐提高 5/4.5 − 1 ≈ 11.1%。如果这段 CPU 工作原本就被 GPU 执行完全覆盖，节省它可能几乎不改变吞吐。

排查顺序如下。

1. 确认施压端能维持目标并发。客户端与服务端同机时注意竞争 CPU 核。
2. 在负载持续时查看 Waiting、Running。请求本来就少时 GPU 自然可能空闲。
3. 查看单个进程和线程。整机 64 个逻辑核中，一个线程占满一个核，整机平均也只有约 1.6%。
4. 在时间线上核对 GPU 空档是否与 CPU 调度、tokenization、同步或数据准备重合。可用离线推理和在线服务对照定位范围，两条路径需尽量统一请求长度、模型配置与批次。
5. 根据证据再改动。例如隔离压测进程、减少逐 token 日志、解决不必要的同步、核对 CUDA Graph 覆盖情况。一次改一项并复测。

### 4.3　KV Cache 同时影响容量与带宽

考虑标准全注意力、各层结构一致、无共享、单卡、无量化附加开销。L 为层数，Hkv 为每层 KV 头数，D 为每个头的维度，s 为每个 KV 元素的字节数。因子 2 分别代表 K 和 V。

$$
M_{token}=2LH_{kv}Ds,\qquad
M_{live}=M_{token}\sum_i T_i.
$$

这里的 T_i 是第 i 条序列已缓存的 token 数。用 GQA 时要读模型配置的 num_key_value_heads。若 L = 32、Hkv = 8、D = 128、KV 为 BF16，

$$
M_{token}=2\times32\times8\times128\times2=131072\ \mathrm{B}=128\ \mathrm{KiB}.
$$

| 每条序列已缓存的长度 | 1 条 | 16 条 | 32 条 | 64 条 |
|---:|---:|---:|---:|---:|
| 1024 | 128 MiB | 2 GiB | 4 GiB | 8 GiB |
| 4096 | 512 MiB | 8 GiB | 16 GiB | 32 GiB |
| 8192 | 1 GiB | 16 GiB | 32 GiB | 64 GiB |

如果引擎可用于 KV 的池子有 20 GiB，按每条 4096 个已缓存 token 估计，可装 40 条。若每条接下来还要缓存 1024 个，按 5120 个位置估计，就只能同时装 32 条。这是理论容量，在线并发还受时延和调度约束。

联系 Day 14。若每块 16 个位置，已缓存 4097 个 token 的请求要占 257 块，共 4112 个位置，末块暂时空 15 个位置。多条请求有公共完整前缀块时，物理占用还可能因共享下降。用滑动窗口、混合层结构、MLA 或多卡并行时，要按实际缓存布局计算。

- **容量压力**　可用块不足时，新的请求可能等待，正在运行的请求也可能被抢占。V1 默认可通过重算恢复，被重复计算的部分会消耗资源并放大尾延迟。
- **带宽压力**　KV 还有空位时，长上下文 Decode 也可能因每轮读取更多历史 KV 而变慢。观察相同并发下不同上下文的 TPOT、ITL 和代表性 Attention kernel。
- **监控口径**　vLLM 通常会预先分配 KV 池。外部显存占用几乎不变时，池内已用比例仍会随请求进入和离开变化。V1 的 kv_cache_usage_perc 为 0.8 表示约 80%。检查抢占计数在本次实验中的增量。

## 5　如何选并发

假设每个请求都输出 128 个 token。服务目标设为 P95 TTFT ≤ 500 ms，P95 TPOT ≤ 40 ms，且无失败。这只是练习目标。下表为另一组假设的在线混合负载数据。

| 并发上限 | 完成 req/s | 输出 token/s | P95 TTFT | P95 TPOT | 两项 P95 均达标 |
|---:|---:|---:|---:|---:|---|
| 1 | 0.75 | 96 | 90 ms | 11 ms | 是 |
| 4 | 2.5 | 320 | 115 ms | 13 ms | 是 |
| 8 | 4.0 | 512 | 145 ms | 17 ms | 是 |
| 16 | 6.0 | 768 | 215 ms | 22 ms | 是 |
| 32 | 8.0 | 1024 | 420 ms | 32 ms | 是 |
| 64 | 8.5 | 1088 | 2100 ms | 53 ms | 否 |

从 32 到 64，输出吞吐增加 6.25%，P95 TTFT 变成 5 倍。按表中已测档位，选 32。进一步可以测 36、40、48、56，验证结论是否稳定，再用真实长度和突发流量复测。若更关注短对话，可收紧 TTFT 目标。若做离线批处理，可按完成总耗时评估。

另一种问法是每秒有多少个请求真正合格。**Goodput** = 同时满足所有逐请求指标的成功请求数 ÷ 测试秒数。比如 100 秒完成 800 个请求，其中 740 个同时合格，则请求吞吐是 8 req/s，Goodput 是 7.4 req/s。两个 P95 分别达标，并不能保证 95% 请求同时达标，因为两项超时的请求集合可能不同。

## 6　在实验室复现一次并发扫描

### 6.1　准备服务

本实验使用 Bash 与 vLLM 0.11.0 的生成服务。选择一张有使用权限且空闲的 GPU，替换下面的设备序号和本地模型目录。模型需支持至少 4096 个位置，且能够装入这张卡。已有服务可以直接复用，记录它的参数并使压测端模型名与服务一致。

```bash
MODEL=/path/to/local/model
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching
```

关闭前缀缓存用于隔离重复命中的影响。0.85 是实验起点。记录启动日志里的 KV 容量、模型 dtype、GPU 型号、vLLM 版本和部署参数。若因容量不足而启动失败，先选更小的模型或缩短长度上限，并相应调整后续实验。

### 6.2　开两个终端采样

选定实际 GPU 序号。每秒一次的采样适合观察趋势，短时变化可能被漏掉。

```bash
nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
  --format=csv -l 1 | tee day17-gpu.csv
```

```bash
while true; do
  date '+%T'
  curl -fsS http://127.0.0.1:8000/metrics |
    grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total|request_(queue|prefill)_time_seconds_(sum|count))([ {]|$)'
  sleep 1
done | tee day17-engine.log
```

对同一个实例和标签，在压测前后记录直方图的 sum 与 count。窗口内平均排队时间为 Δsum / Δcount，单位秒，要求 Δcount > 0 且中途实例未重启。P95 需使用 bucket 分布或逐请求数据。计数器的历史累计值不能直接当作本轮结果。需要看 CPU 时，用 `ps -eo pid,pcpu,comm,args --sort=-pcpu | head -20` 找进程，再用 `top -H -p 进程号` 查看各线程。

### 6.3　在另一个终端发起请求

先改 MODEL。脚本会为每次扫描创建独立结果目录。保持输出长度可比，固定随机种子和输入输出目标长度。小规模预热不计入正式结果。

```bash
set -euo pipefail
MODEL=/path/to/local/model
OUT=$(mktemp -d ./day17-results-XXXXXX)
echo "$OUT"
common=(
  --backend vllm --base-url http://127.0.0.1:8000
  --endpoint /v1/completions --model "$MODEL"
  --dataset-name random --seed 17
  --random-input-len 512 --random-output-len 128
  --random-range-ratio 0 --ignore-eos --request-rate inf
)
vllm bench serve "${common[@]}" --num-prompts 16 --max-concurrency 4
for c in 1 2 4 8 16 32 64; do
  echo "C=$c  $(date '+%T')"
  vllm bench serve "${common[@]}" \
    --num-prompts 256 --max-concurrency "$c" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --goodput ttft:500 tpot:40 --save-result \
    --result-dir "$OUT" --result-filename "c${c}.json"
done
```

`inf` 让压测端尽快发请求，配合并发上限近似实现完成一个补一个。它不模拟固定到达率。检查成功数、失败数和实际生成 token 总数。256 个请求适合初筛，64 并发时只有约四轮请求量，P99 特别不稳定。重点档位增加到 1024 个或更多，重复至少三次，报告离散程度。若只想快速验证命令，先把循环改为 1、8 两档，每档 16 个请求。

### 6.4　汇总 JSON

在刚完成扫描的终端运行，OUT 变量应仍然存在。

```bash
python3 - "$OUT" <<'PY'
import json, pathlib, sys
folder = pathlib.Path(sys.argv[1])
files = sorted(folder.glob("c[0-9]*.json"), key=lambda p: int(p.stem[1:]))
if not files:
    raise SystemExit("没有找到压测结果，请检查 OUT")
keys = ["completed", "request_throughput", "output_throughput",
        "p95_ttft_ms", "p95_tpot_ms", "p95_itl_ms", "p95_e2el_ms", "request_goodput"]
print("C", *keys, sep="\t")
for path in files:
    data = json.loads(path.read_text())
    values = [data.get(k) for k in keys]
    print(path.stem[1:], *(round(x, 2) if isinstance(x, float) else x
                            for x in values), sep="\t")
PY
```

### 6.5　第二轮只改一个变量

| 希望验证的猜想 | 实验改动 | 重点指标 |
|---|---|---|
| 长输入导致排队或 Prefill 增长 | 并发固定，输入从 512 增至 2048，输出仍为 128 | TTFT、队列时间、Prefill 时间、KV 使用率 |
| 生成变长使 KV 压力增大 | 输入 512，输出从 128 增至 512 | TPOT、ITL、抢占增量、输出吞吐 |
| 混合批次里的长 Prefill 干扰 Decode | 输入 2048、输出 128，保持并发，分别用 1024、2048、4096 的单轮预算重启服务 | P95 ITL、P95 TTFT、Goodput |
| 在真实到达率下会不会积压 | 以饱和完成速率的 70%、90%、110% 作为有限时长实验的目标到达率，去掉并发限制或核对其没有生效限速 | 实际发送速率、队列趋势、完成速率、失败率 |

V1 的分块 Prefill 调度通常优先推进 Decode。较小的单轮预算可能让既有请求出字更平滑，较大的预算可能让长输入更快完成。若预算已经用不完，提高上限可能毫无效果。关注瓶颈变化并复测。

## 7　如何根据实验现象做判断

| 观测到的现象 | 先检验的解释 | 下一步 |
|---|---|---|
| 吞吐持续增加，P95 仍达标 | 批处理仍有收益 | 增加并发并缩小扫描步长 |
| 吞吐趋平，Waiting 和排队时间上升，TPOT 较稳 | 新请求等待入场 | 检查序列上限、KV 可用量、单轮预算，核实到达率 |
| Waiting 不多，长输入的 TTFT 很高 | 输入处理或前端分词耗时高 | 分别比较服务端 Prefill、客户端 TTFT 和分词耗时 |
| KV 用量较低、上下文增长时 TPOT 上升 | Attention 读 KV 的带宽压力 | 固定 batch 对照上下文长度，采样关键 kernel |
| KV 接近满，抢占持续增加 | 容量不足，发生重算 | 减小活跃序列上限或长度，观察抢占与 Goodput 是否改善 |
| 有持续积压，GPU 时间线却有大空档 | CPU、同步或传输可能在关键路径 | 检查热点线程、输入准备及 CUDA 时间线 |
| GPU-Util 接近 100%，吞吐仍可增长 | GPU 持续在忙，可能仍有可利用资源 | 观察每轮 token 数、步耗时和带宽、算力计数器 |

## 8　今天的学习安排与验收

| 时间 | 任务 | 产出 |
|---|---|---|
| 45 分钟 | 手算第 1 至 3 节 | 解释 532 个位置与 20 个输出的区别 |
| 45 分钟 | 手算 KV 和观察监控接口 | 估算自己的模型每 token 的 KV 字节数 |
| 90 分钟 | 扫并发，保存并汇总数据 | 两张图，横轴都为并发，纵轴分别为输出吞吐和 P95 TTFT |
| 60 分钟 | 选择一个猜想做对照实验 | 一条有对照证据的瓶颈判断 |
| 30 分钟 | 复盘，准备面试表达 | 写出工作负载、指标、原因、取舍和推荐并发 |

**自测**

1. 客户端有 64 个在途请求，单轮最多处理 32 条序列，实际 Decode batch 一定为 32 吗？
2. 单轮从 8 条 16 ms 变为 16 条 32 ms，吞吐和单用户速度各有什么变化？
3. 一个模型有 32 层、8 个 KV 头、128 维、BF16 KV。24 条请求各已缓存 2048 个 token，共占多少 KV？
4. 为什么 P95 TTFT 和 P95 TPOT 都达标时仍要检查 Goodput？

**参考答案**

1. 不一定。还受 Prefill、预算、可用 KV 块和实际请求状态约束。
2. 两档都是 500 token/s，单用户速度从 62.5 降到 31.25 token/s。
3. 24 × 2048 × 128 KiB = 6 GiB，忽略共享和额外开销。
4. 两个分位数聚合的是不同的指标，违约请求可能不同。Goodput 按同一请求同时满足所有条件统计。

**面试复盘模板**

> 我在 ___ GPU 上用 ___ 模型和 ___ 精度，固定输入与输出为 ___ 和 ___ token。并发从 ___ 提高到 ___，输出吞吐从 ___ 变成 ___，P95 TTFT 和 TPOT 分别变化了 ___。结合 ___ 监控，我推测主要瓶颈是 ___。固定其他参数，只修改 ___ 后，___ 指标发生了 ___ 变化。在 ___ 延迟要求下，我会选择 ___ 档，并用真实流量复核。

## 9　延伸阅读

- [vLLM v0.11.0 的调度与抢占优化](https://docs.vllm.ai/en/v0.11.0/configuration/optimization.html)
- [vLLM v0.11.0 的服务端参数](https://docs.vllm.ai/en/v0.11.0/configuration/engine_args.html)
- [vLLM v0.11.0 的 bench serve 参数](https://docs.vllm.ai/en/v0.11.0/cli/bench/serve.html)
- [V1 的指标定义与日志实现](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/metrics/loggers.html)
- [压测端的 calculate_metrics 和结果字段](https://docs.vllm.ai/en/v0.11.0/api/vllm/benchmarks/serve.html)
- [NVIDIA NVML 对 utilization 的定义](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)
- [How to Scale Your Model 的推理性能分析](https://jax-ml.github.io/scaling-book/inference/)
