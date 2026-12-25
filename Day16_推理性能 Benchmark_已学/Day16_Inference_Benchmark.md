# Day 16｜大模型推理性能 Benchmark

**今天的任务**　给一台运行 vLLM 的 GPU 选一个合适的并发上限。你需要解释用户多久看到开头、阅读中途会不会卡、服务器一秒能输出多少内容，以及显存还有多少余量。

**适用范围**　沿用 Day 13 的 vLLM v0.11.0，学习单机、单卡、在线、流式文本生成。下文数字是教学算例。实验部分提供可复现的命令，实际结果要在自己的 GPU 上测量。

## 1. 先确定观察位置

Day 9 的 CUDA Event 可以测 GPU 上一段工作的耗时。今天把秒表放在发请求的客户端，用单调时钟记录请求发出和流式结果到达的时刻。服务端的排队、GPU 运算和网络传输都可能影响这个秒表。

| 问题 | 指标 | 一个样本从哪里来 | 常见单位 |
|---|---|---|---|
| 要等多久才有第一个输出？ | TTFT，Time to First Token | 每条成功且有输出的请求 | ms |
| 开头之后平均多久出一个 token？ | TPOT，Time per Output Token | 每条输出至少 2 个 token 的请求 | ms/token |
| 刚才那次停顿有多久？ | ITL，Inter-Token Latency | 每对相邻输出的间隔 | ms |
| 从发出到收完用了多久？ | E2EL，End-to-End Latency | 每条成功请求 | ms 或 s |
| 整个服务每秒能做多少工作？ | Throughput，吞吐量 | 整个测量窗口 | req/s 或 tok/s |
| 典型情况和慢的一端差多远？ | P50、P95，百分位数 | 对指定的一组样本做统计 | 跟原指标一致 |
| 压测期间最多用了多少显存？ | Peak VRAM，峰值显存 | 指定 GPU、进程或分配器在指定时间段的峰值 | MiB 或 GiB |

## 2. 用 5 个 token 手算一次

假设每个流式事件恰好携带一个 token。下面的 T1～T5 是模型输出序列中的位置。一个 token 可以是一个字、词的一部分，或一段其他文本。

| 客户端事件 | 从发出请求算起 | 距上个事件 | 记录值 |
|---|---:|---:|---|
| 发出请求 | 0 ms | — | 起点 |
| 收到 T1 | 300 ms | 300 ms | TTFT |
| 收到 T2 | 320 ms | 20 ms | ITL 1 |
| 收到 T3 | 340 ms | 20 ms | ITL 2 |
| 收到 T4 | 420 ms | 80 ms | ITL 3 |
| 收到 T5 | 440 ms | 20 ms | ITL 4 |

### 2.1 TTFT 测量开头的等待

记发送时刻为 $t_0$，第 $i$ 个输出到达的时刻为 $t_i$。首 token 延迟为 $t_1-t_0=300$ ms。用户点击发送后，屏幕空白了约 0.3 秒。

逐步追踪 Day 13 学过的调用链。

1. 客户端发送 HTTP 请求。API Server 解析输入，执行分词等预处理。
2. 请求抵达 Engine Core。Scheduler 需要安排计算并获得足够的 KV Cache 块，高负载时可能排队。
3. GPU Worker 执行 Prefill，处理尚未缓存的输入 token，建立 KV Cache。在常规自回归生成中，最后一个输入位置的 logits 就能用于采样 T1。
4. 服务端把结果转成文本并流式发送，客户端收到首个输出。

假设以上各段互不重叠，分别花费 15、180、95、10 ms，合计 300 ms。如果只把 95 ms 的部分减半，TTFT 变成 252.5 ms，改善约 15.8%。这说明定位瓶颈时要先看排队占比。实际链路可能重叠，不能随意相加不同测点的统计值。

**对照实验**　并发 1、关闭前缀复用，逐步增加输入长度，观察 TTFT。然后固定输入长度，提升到达率，观察排队时间。两次实验把“输入变长”和“等待执行”分开了。

### 2.2 ITL 记录每一次停顿

对 $i=2,\ldots,N$，有 $\mathrm{ITL}_i=t_i-t_{i-1}$。本例得到 [20, 20, 80, 20] ms。用户在 T3 后等了平常的 4 倍。

Day 15 的 Continuous Batching 允许每轮加入新请求。假设某条请求正在 Decode，下一轮又安排了其他请求的 Prefill，整轮执行可能变长。这个现象会反映在输出间隔中。抢占、CPU 忙碌、代理缓冲和网络抖动也可能使间隔变长。单个尖峰只能提示你去哪里查。

**测量细节**　vLLM v0.11.0 的文本 Completions 压测客户端根据含有非空 choices 列表的流式事件打时间戳。一次事件可以带多个 token，也可能携带空文本。因而客户端实际观测的 ITL 可能是相邻事件间隔。若要分析 GPU 每轮 Decode 耗时，应结合服务端追踪。非流式接口只返回最终结果，单次总耗时无法还原每个间隔。

### 2.3 TPOT 把一条请求概括成一个数

从首 token 到最后一个 token 花费 $440-300=140$ ms。5 个输出之间只有 4 个间隔，因此

$$
\mathrm{TPOT}=\frac{\mathrm{E2EL}-\mathrm{TTFT}}{N-1}
=\frac{440-300}{5-1}=35\ \mathrm{ms/token}.
$$

- 首 token 之后的平均输出速率约为 $1000/35=28.6$ tok/s。
- 包括开头等待，这条请求实际拿到 5 个 token 耗时 0.44 s，即约 11.4 tok/s。
- 若只生成 1 个 token，首 token 后没有间隔。vLLM v0.11.0 不把这类请求纳入 TPOT 分布，在内部计算 Goodput 时另作零值处理。

比较两条请求，A 的间隔为 [35, 35, 35, 35]，B 为 [20, 20, 80, 20]。它们的 TPOT 都是 35 ms/token，最长停顿分别是 35 和 80 ms。TPOT 反映平均节奏，ITL 分布保留了波动。

### 2.4 用 E2EL 判断该优化哪一段

对同一条请求、同一套时间边界，有

$$
\mathrm{E2EL}=\mathrm{TTFT}+(N-1)\times\mathrm{TPOT}.
$$

假设 TTFT 为 500 ms，TPOT 为 20 ms/token。

| 输出长度 | E2EL | TTFT 减少 100 ms 能省 | TPOT 减少 2 ms/token 能省 |
|---:|---:|---:|---:|
| 6 | 600 ms | 100 ms | 10 ms |
| 501 | 10.5 s | 100 ms | 1000 ms |

短答案的总耗时对首 token 等待更敏感，长答案会累积每一步的延迟。即使是长答案，用户能否尽早开始阅读仍取决于 TTFT。这个公式对单条请求成立，直接把两个 P95 代进去通常算不出 E2EL 的 P95。

## 3. P50 与 P95 的样本到底是什么

把一组延迟从小到大排列。P50 是中位数，P95 描述靠近慢端的位置。若某组请求的 P95 TTFT 是 800 ms，可近似读成每 100 个请求约有 95 个能在 800 ms 内开始返回。分位数是样本分布的统计量，不能保证未来的每个时间窗口都达到相同比例。

**可手算的例子**　100 条成功请求中，90 条首 token 等 100 ms，10 条等 1500 ms。均值是 240 ms，P50 是 100 ms，P95 是 1500 ms。如果只汇报平均值，读者很难想到有十分之一的请求要等 1.5 秒。

**vLLM v0.11.0 的汇总方式**

| 指标 | 送进百分位数函数的数据 | 读法 |
|---|---|---|
| P95 TTFT | 一条成功请求一个首 token 延迟 | 首次等待的慢端 |
| P95 TPOT | 每条符合条件的请求一个平均值 | 整体输出节奏偏慢的请求 |
| P95 ITL | 合并所有成功请求记录的间隔 | 所有间隔中偏慢的一端，长输出贡献更多样本 |
| P95 E2EL | 每条成功请求一个总耗时 | 收完整个答案要等多久 |

举例，短请求 A 有 2 个输出，间隔 100 ms。长请求 B 有 101 个输出，100 个间隔都是 10 ms。假设每个事件一个 token。

- Mean TPOT = (100 + 10) / 2 = 55 ms/token，每条请求权重一样。
- Mean ITL = (100 + 100 × 10) / 101 ≈ 10.89 ms，每个间隔权重一样。
- 按 NumPy 默认线性插值，P95 TPOT = 95.5 ms/token，P95 ITL = 10 ms。只有两条请求，这个例子只用来理解算法。

更稀少的卡顿可能躲过 P95。比如每条请求有 100 个间隔，其中 99 个是 10 ms，1 个是 1 s。合并后 P95 ITL 仍为 10 ms，但每个用户都遇到了卡顿。可以加报“至少有一次间隔超过 200 ms 的请求占比”。200 ms 是练习阈值。

### 无需 GPU 的复算

安装了 NumPy 的 Python 环境即可运行。vLLM v0.11.0 的压测汇总也使用 np.percentile，样本很少时要注意插值。

```python
import numpy as np

t = np.array([300, 320, 340, 420, 440])  # 发出请求为 0 ms
itl = np.diff(t)
ttft, e2el = t[0], t[-1]
tpot = (e2el - ttft) / (len(t) - 1)
print(ttft, itl.tolist(), tpot, e2el)
assert tpot == itl.mean() == 35

intervals = [[100], [10] * 100]
request_means = [np.mean(x) for x in intervals]
all_gaps = np.concatenate(intervals)
for name, data in [("TPOT", request_means), ("ITL", all_gaps)]:
    print(name, "mean", np.mean(data), "P50/P95", np.percentile(data, [50, 95]))
ttfts = [100] * 90 + [1500] * 10
print("TTFT", np.mean(ttfts), np.percentile(ttfts, [50, 95]))
```

## 4. Throughput 衡量整个服务的产能

假设压测从发起首批请求到本轮结束共 10 秒，成功完成 40 条请求，每条输入 512、输出 128 个 token。并发时，多条请求在同一时段执行，分母取整轮经过的时间。把每条请求的 E2EL 相加会重复计算重叠的时间。

| 名称 | 算式 | 数值 |
|---|---|---:|
| Request Throughput | 成功请求数 / 总秒数 | 4 req/s |
| Output Token Throughput | 成功请求输出 token 总数 / 总秒数 | 512 tok/s |
| Total Token Throughput | 成功请求输入和输出 token 总数 / 总秒数 | 2560 tok/s |

输入 token 和输出 token 对应的工作负载不同。只引用 2560 tok/s 容易让人误解为每秒能生成 2560 个新 token。建议同时写清输入和输出长度、并发上限、输出吞吐与请求吞吐。

### 为什么单个用户变慢，整机却变快了

看一个只考虑稳态 Decode 的简化模型。假设每轮每条活跃序列都生成 1 个 token，不考虑请求进出和 Prefill。

| 同时活跃序列 | 每轮耗时 | 每条序列的速度 | 整卡输出速度 |
|---:|---:|---:|---:|
| 1 | 20 ms | 50 tok/s | 50 tok/s |
| 8 | 40 ms | 25 tok/s | 200 tok/s |

第二行每轮处理 8 条序列，权重读取等开销可以分摊，8 倍工作量只花了 2 倍时间。整卡吞吐变为 4 倍，单个用户的间隔却翻倍了。真实系统中批次动态变化，还会穿插 Prefill，必须实测。

### 加一项面试常问的 Goodput

假设约定一条请求要同时满足 TTFT ≤ 500 ms、TPOT ≤ 40 ms/token 才算达标。若 10 秒内成功的 40 条请求只有 32 条达标，Goodput 为 3.2 req/s。两个阈值仅用于练习。评估是否可上线时还要关注超时、错误、真实长度分布和持续负载。

## 5. Peak VRAM 到底测到了什么

峰值显存是观察窗口内的最大显存占用。启动阶段有权重加载、编译和 CUDA Graph 捕获，服务就绪后则有缓存池、运行时工作区和临时张量等。报告时分开记录启动峰值、空闲基线和压测峰值。

| 测量方式 | 能回答什么 | 限制 |
|---|---|---|
| nvidia-smi 的 memory.used | 指定 GPU 的整卡用量 | 含其他进程，定时采样可能漏掉瞬时峰值 |
| torch.cuda.max_memory_allocated() | 当前进程由 PyTorch 分配给张量的显存峰值 | 看不到另一个进程中的 vLLM Worker |
| torch.cuda.max_memory_reserved() | 当前进程由 PyTorch 缓存分配器管理的显存峰值 | 已包含其管理的已分配部分，不能再加 allocated |
| vllm:kv_cache_usage_perc | KV Cache 池的使用比例，1 表示 100% | 仅描述池内使用情况 |

**连接 Day 14**　vLLM 在初始化时为 KV Cache 分配张量，Scheduler 为请求分配和归还的是其中的块。假设池的容量为 12 GiB，使用率从 25% 升至 75%，对应的已用块容量从 3 GiB 增到 9 GiB。整卡实际占用可能几乎没有变化。临近池容量上限时，需同时查看等待队列、抢占计数和延迟。

复习标准全注意力模型的 KV 大小。假设单卡、32 层、8 个 KV 头、head_dim 为 128，每元素 2 字节，则每个缓存 token 的 K 和 V 合计占 2 × 32 × 8 × 128 × 2 = 131072 字节，即 128 KiB。4096 个缓存 token 约需 512 MiB。此估算忽略块取整、共享、量化元数据和并行切分，示例参数与后面选用的实验模型无关。

## 6. 在实验室 GPU 上做一次可复现的压测

### 6.1 固定实验条件

准备一张获分配且空闲的 NVIDIA GPU，在已有 vLLM v0.11.0 环境运行。下面以 GPU 0 和 Qwen2.5-1.5B-Instruct 为例。按实际分配更改卡号，若已有本地模型，可在两个终端将 MODEL 改为相同的本地模型目录。以下命令假设客户端和服务器在同一台机器，使用 Bash。

**终端 A，启动服务。** 若已有相同配置的服务，直接复用。

```bash
nvidia-smi
vllm --version
MODEL=Qwen/Qwen2.5-1.5B-Instruct
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching
```

关闭前缀缓存便于比较不同并发，避免重复输入命中缓存干扰结果。0.80 是本次实验选用的显存预算比例，实际占用以监控为准。记录启动日志中的 dtype、KV Cache 容量以及实际生效的调度参数。

**终端 B，预热并扫描并发。** 服务就绪后运行。脚本每组保存压测 JSON 和对应的 GPU 采样文件。GPU 要填与终端 A 对应的 nvidia-smi 物理编号。采样覆盖本次压测客户端进程的运行窗口，包含客户端初始化和探测请求，不含服务启动阶段。

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct
GPU=0
OUT=$(mktemp -d day16-XXXXXX)
echo "$OUT"
curl -fsS http://127.0.0.1:8000/v1/models
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total,memory.used \
  --format=csv > "$OUT/gpu.csv"
vllm --version > "$OUT/version.txt"

run_day16_bench() {
  vllm bench serve --backend vllm --model "$MODEL" \
    --host 127.0.0.1 --port 8000 --endpoint /v1/completions \
    --dataset-name random --random-input-len 512 --random-output-len 128 \
    --random-range-ratio 0 --ignore-eos --seed 42 \
    --request-rate inf --max-concurrency "$1" --num-prompts "$2" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --goodput ttft:500 tpot:40 \
    --save-result --result-dir "$OUT" --result-filename "$3.json"
}

run_day16_group() (
  set -e
  c=$1
  nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used \
    --format=csv,noheader,nounits -lms 100 > "$OUT/c${c}.csv" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
  run_day16_bench "$c" 100 "c${c}"
)

run_day16_bench 8 16 warmup && {
  for c in 1 4 8 16 32; do
    run_day16_group "$c" || break
  done
}
```

**参数要点**

- `--num-prompts 100` 表示整轮计划发 100 条请求。`--max-concurrency 8` 表示客户端最多放行 8 个在途请求。Scheduler 每轮实际处理的序列数，还取决于可运行请求、token 预算和 KV Cache。
- `--request-rate inf` 使客户端尽快发请求，受并发上限约束。等待客户端并发名额的时间没有算进 v0.11.0 单条请求的 TTFT，整轮耗时仍在计时。要模拟外部流量，可移除并发上限并从较低的有限请求率逐步提高。
- `--ignore-eos` 用于减少自然结束造成的长度差异。随机数据控制的是目标长度，应核对实际输入和输出 token 总数。真实聊天还要用实际的提示词与长度分布复测，允许自然结束。
- 第一次用 100 条看趋势。选择有代表性的并发点，将每组增加到数百或上千条，重复至少 3 轮，尤其要让高并发组有足够的持续运行时间。100 条请求的 P99 很容易受一个异常值影响。
- 预热数据单独保留。若某个并发组首次触发编译或图捕获，可用同并发先预热再重测。多轮实验尽量交替并发顺序，检查温度和共享负载的影响。

### 6.2 自动把结果压缩成表格

在刚才的终端 B 运行。脚本读取 v0.11.0 的结果字段，每组一行，延迟为毫秒，显存为 MiB。若结果缺少必要字段，先检查版本和命令参数。

```bash
python - "$OUT" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("并发 成功数 req/s 输出tok/s 达标req/s TTFT50 TTFT95 TPOT95 ITL95 E2EL95 峰值MiB")
keys = ["request_throughput", "output_throughput", "request_goodput",
        "p50_ttft_ms", "p95_ttft_ms", "p95_tpot_ms", "p95_itl_ms", "p95_e2el_ms"]
for f in sorted(root.glob("c[0-9]*.json"), key=lambda p: int(p.stem[1:])):
    d = json.loads(f.read_text())
    with f.with_suffix(".csv").open() as stream:
        values = [int(row[1]) for row in csv.reader(stream)
                  if len(row) == 2 and row[1].strip().isdigit()]
    print(f.stem[1:], d["completed"], *(round(d[k], 2) for k in keys),
          max(values, default="N/A"))
    if d["completed"] != 100:
        print("请核对成功数与计划数，并检查超时和错误")
PY
```

成功数检查以本次每组 100 条为准。修改实验规模后请同步修改这个检查值。监控采样值小于等于相同时间段内真实峰值，100 ms 内出现又消失的尖峰可能被漏掉。

**终端 C，压测中观察服务端。** 可以重复运行下列命令，观察多次快照。

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep -E \
'^vllm:(num_requests_waiting|num_requests_running|kv_cache_usage_perc|num_preemptions_total|request_(queue|prefill|decode)_time_seconds_(sum|count))'
```

队列长度和 KV 使用率看当前值。抢占计数看一轮前后增量。时间直方图的 sum、count 是累计值，用同一组标签下的 Δsum / Δcount 得到区间均值，注意单位是秒且 Δcount 要大于 0。要计算服务端 P95 需要桶分布或原始样本。客户端的 P95 可直接读压测结果。

### 6.3 练习选并发上限

下表为自拟数据，假设所有请求均成功且每条输出 128 个 token。目标为 P95 TTFT ≤ 500 ms 且 P95 TPOT ≤ 40 ms/token，在两项都满足的候选中选输出吞吐最高者。

| 并发上限 | 输出 tok/s | P95 TTFT（ms） | P95 TPOT（ms/token） | P95 ITL（ms） |
|---:|---:|---:|---:|---:|
| 1 | 60 | 90 | 17 | 20 |
| 4 | 205 | 150 | 21 | 27 |
| 8 | 350 | 260 | 25 | 36 |
| 16 | 490 | 460 | 34 | 55 |
| 32 | 520 | 1250 | 65 | 110 |

选 16。升到 32 只多了约 6.1% 的输出吞吐，首 token 和平均输出间隔的 P95 都超出目标。再测 18、20、24 等中间点，可以进一步找出可用范围。两个指标分别满足 P95 约束，并不保证至少 95% 的请求同时满足两项，需要逐条计算联合达标率。

## 7. 用指标提出假设，再用对照实验验证

| 现象 | 优先考虑 | 下一步 |
|---|---|---|
| TTFT P95 上升，TPOT 平稳 | 排队变长、长输入增多、缓存命中率下降 | 固定长度，观察等待队列和 queue time，再比较 prefill time |
| TPOT 和 ITL 一起上升 | 单轮执行变慢、上下文变长、同时活跃序列增加 | 固定输入输出长度，降低并发，查看运行请求数和 GPU 时间线 |
| TPOT 平稳，偶发长停顿 | 长 Prefill 插入、抢占、网络或客户端缓冲 | 查对应时间的抢占增量，比较同机直连与经过代理的流式结果 |
| 吞吐几乎不涨，P95 明显上升 | 系统趋近饱和或压测端受限 | 检查客户端 CPU 和网络，再按更小的步长调整负载 |
| 整卡显存稳定，KV 使用率很高 | 预分配池中的可用块减少 | 看抢占和队列，再降低并发或缩短上下文做验证 |

**再做两组实验**

1. 固定并发 1、输出 128，输入依次为 128、512、2048。比较 TTFT，记录 TPOT 是否也发生变化。更长的上下文也可能增加 Decode 读取 KV 的工作量。
2. 固定并发 8、输入 512，输出依次为 32、128、512。比较 E2EL 与 TPOT，解释输出长度带来的累积效应。每次确认输入加输出长度在模型上下文上限内。

## 8. 今天的 4～6 小时安排

| 时长 | 内容 | 验收方式 |
|---|---|---|
| 45 分钟 | 手算时间线、用 NumPy 复算 | 能解释 N−1、TPOT 和 ITL 权重 |
| 45 分钟 | 阅读压测客户端和汇总源码 | 找到发请求、首事件、后续间隔和百分位数计算 |
| 90 分钟 | 扫描并发，采集显存和队列 | 得到至少 5 行可对比记录 |
| 60 分钟 | 做一组控制变量实验 | 提出一个假设并用数据验证 |
| 30 分钟 | 写实验结论 | 给出满足约束的并发点和局限性 |

**实验报告模板**

> 在 ___ 张 ___ GPU 上，以 vLLM ___、模型 ___、精度 ___、前缀缓存 ___、输入 / 输出长度 ___、请求率 ___ 和每组 ___ 条请求进行压测。并发上限从 ___ 提高到 ___ 后，输出吞吐从 ___ 增加到 ___ tok/s，P95 TTFT 从 ___ 变为 ___ ms，P95 TPOT 从 ___ 变为 ___ ms/token，P95 ITL 为 ___ ms。整卡采样峰值为 ___ MiB，失败率为 ___。根据 ___ 约束，我选择 ___。我用 ___ 指标验证了 ___，尚未验证 ___。

### 自测题

1. 请求首 token 花 600 ms，生成 101 个 token，最后一个在 2600 ms 到达。TPOT 和首 token 之后的速度各是多少？
2. 客户端在 300、330、360 ms 收到 3 个事件，分别包含 1、2、2 个 token。能确定每个 token 的真实到达间隔吗？按事件观测的间隔和按 token 数计算的 TPOT 分别是多少？
3. 如果每个请求只输出 1 个 token，该重点看哪些指标？
4. 500 条请求中 50 条超时，剩余请求的 P95 TTFT 只有 100 ms，能否只用这个 P95 表示体验很好？

**参考答案**

1. (2600 − 600) / 100 = 20 ms/token，对应 50 tok/s。
2. 无法还原服务端每个 token 的生成时刻。客户端观测到两个 30 ms 的事件间隔。TPOT 为 (360 − 300) / 4 = 15 ms/token。
3. TTFT、E2EL、请求吞吐、错误率和资源占用。没有首 token 后的间隔可供分析。
4. 超时率为 10%，只报告成功请求会漏掉最差的一批体验。报告总请求数、成功率、超时率及延迟的统计范围。

## 9. 源码阅读路线与参考资料

按顺序阅读前三项即可掌握本次压测的数据来源。不同工具对 ITL 的命名可能不同，比较前先核对公式。

1. [vLLM v0.11.0 压测命令](https://docs.vllm.ai/en/v0.11.0/cli/bench/serve.html) — 查找 max-concurrency、request-rate、metric-percentiles 和 goodput。
2. [请求计时实现](https://docs.vllm.ai/en/v0.11.0/api/vllm/benchmarks/lib/endpoint_request_func.html) — 搜索 async_request_openai_completions，跟踪 st、output.ttft、output.itl 和 output.latency。
3. [统计汇总实现](https://docs.vllm.ai/en/v0.11.0/api/vllm/benchmarks/serve.html) — 搜索 calculate_metrics、tpots.append、itls += 和 np.percentile。
4. [vLLM V1 指标实现](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/metrics/loggers.html) · [KV Cache 初始化](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/worker/gpu_model_runner.html) · [调度和性能优化](https://docs.vllm.ai/en/v0.11.0/configuration/optimization.html)
5. [NVIDIA 推理指标定义](https://docs.nvidia.com/nim/benchmarking/llm/metrics) · [nvidia-smi 采样](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [PyTorch 显存管理](https://docs.pytorch.org/docs/2.9/notes/cuda.html#memory-management) · [NumPy percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html)
