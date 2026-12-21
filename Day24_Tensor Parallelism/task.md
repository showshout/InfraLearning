Day 24：Tensor Parallelism

学习：DP、TP、PP、EP 的区别；权重切分；AllReduce、AllGather、ReduceScatter。

实验：如果实验室有两张合适的 GPU，使用 PyTorch Distributed 实现双进程 NCCL AllReduce，再尝试 TP=2 的模型推理。只有单卡时可用 CPU Gloo 理解 collective，并模拟 TP 权重切分。

阅读：PyTorch Distributed，vLLM 并行配置文档。

产出：TP / 分布式基本实验及通信示意图。
