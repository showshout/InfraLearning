Day 17：并发与吞吐优化

学习内容
- 并发量、Batch Size、TTFT、吞吐量间的关系。
- GPU 利用率、CPU 调度开销、KV Cache 占用。

代码实验
1. 固定模型、输入和输出长度，逐渐增加并发量。
2. 记录输出 tokens/s、平均 TTFT、P95 TTFT、TPOT、GPU 利用率和 KV Cache 使用情况。
3. 分析吞吐饱和点、尾延迟恶化、排队、抢占。
4. 验证可能的瓶颈，不要仅凭 GPU 利用率下结论。

源码阅读：Scheduler Token Budget 与批处理配置。

产出：并发-吞吐曲线、并发-P95 延迟曲线及分析。
