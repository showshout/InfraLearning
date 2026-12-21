Day 18：KV Cache 与显存优化

学习内容
- KV Cache 显存计算、GQA、长上下文、Prefix Caching。
- Block 使用情况、缓存命中及其对 TTFT 的影响。

代码实验
1. 比较不同 Prompt 长度。
2. 比较不同并发数。
3. 用重复前缀与不重复前缀测试 Prefix Caching 开启/关闭的影响，区分冷缓存与热缓存。
4. 记录 vLLM 缓存使用率和可用 Block 数，而不只看 nvidia-smi（框架可能预分配缓存）。

源码阅读：KV Cache Manager、Block Pool、Prefix Cache。

产出：KV Cache 显存分析与 Prefix Caching 性能报告。
