Day 13：vLLM 整体架构与源码调用链

学习内容
- API Server、Engine Core、Scheduler、KV Cache Manager、GPU Worker、Model Runner。
- 请求入队、调度、执行、采样、结果返回的流程。

代码实验
1. 启动 vLLM 服务并发送单个请求。
2. 从请求入口追踪请求对象如何进入 Engine Core。
3. 找到 Scheduler 调度及 KV Cache 分配位置。
4. 找到 GPU Worker / Model Runner 执行模型的位置。
5. 跟踪输出如何返回客户端。

重点源码（以本地版本为准）
- `vllm/entrypoints/`
- `vllm/v1/engine/core.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu_model_runner.py`

产出：一张请求执行调用链图、模块职责说明。
