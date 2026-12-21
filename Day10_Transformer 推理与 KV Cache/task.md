Day 10：Transformer 推理与 KV Cache

学习：
- Prefill / Decode。
- Attention、GQA、MHA。
- KV Cache 的生成、读取和存储。
- 显存计算。
- TTFT、TPOT。
实验：
1. 实现简化版 Attention。
2. 写一个不使用 KV Cache 的自回归推理 Demo。
3. 加入 KV Cache。
4. 比较两种实现的计算时间。
阅读：PagedAttention 论文的 Introduction、Background、Design。

产出： 一个 KV Cache Demo + 显存计算表。