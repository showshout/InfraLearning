Day 15：Continuous Batching 与 Scheduler

学习内容
- Static Batching、Dynamic Batching、Continuous Batching。
- Request Queue、FCFS、Token Budget。
- Waiting / Running 请求、Request Preemption。

代码实验
1. 创建不同输入长度、输出长度、到达时刻的模拟请求。
2. 实现静态 Batch 基准和连续调度策略。
3. 限制每个调度 Step 的 Token Budget。
4. 在请求结束后释放 Block、动态加入新请求。
5. 比较等待时间、完成时间及模拟调度资源利用率。

源码阅读：`vllm/v1/core/sched/scheduler.py`；关注请求入队、预算分配、KV Cache 不足和抢占逻辑。

产出：Scheduler 模拟器和调度策略对比。

求职：开始准备和投递首批匹配岗位。
