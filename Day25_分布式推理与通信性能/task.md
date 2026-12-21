Day 25：分布式推理与通信性能

学习：PCIe、NVLink、NCCL、GPU 拓扑、通信与计算的权衡。

实验：在硬件允许的情况下比较同一模型 TP=1 和 TP=2 的吞吐与延迟，并记录 GPU 拓扑及显存变化；单卡无法完成实际多卡 NCCL 性能测试时，整理原理和限制，不虚构测试数据。

阅读：NCCL 文档、vLLM Distributed Serving / Parallelism 文档。

产出：单卡与多卡性能分析（或明确标注的理论分析）。
