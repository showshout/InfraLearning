Day 16：推理性能 Benchmark

学习内容：TTFT、TPOT、ITL、Throughput、P50/P95、Peak VRAM。

代码实验
1. 使用 `vllm bench serve` 建立在线 Benchmark；运行 `--help` 确认本地版本参数。
2. 固定模型、精度和软硬件版本。
3. 选择并发 1/2/4/8、输入 256/512/1024 tokens、输出 128/256 tokens 中有代表性的 4～6 组进行测试。
4. 预热并重复测试，记录原始数据。

阅读：vLLM Benchmark CLI 文档。

产出：标准化测试脚本、CSV 和第一份性能图表。

指标说明
- TTFT：请求发出至收到首 Token 的时间
- TPOT：首 Token 之后的平均每输出 Token 时间
- ITL：相邻输出 Token 的时间间隔
- Throughput：单位时间内处理的请求数或 Token 数，明确计算口径
- P50 / P95：指标的中位数和 95 分位数
- Peak VRAM：GPU 峰值显存占用
