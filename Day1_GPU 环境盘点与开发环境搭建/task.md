Day 1：GPU 环境盘点与开发环境搭建
环境准备

学习内容：
- Linux 常用命令、SSH、tmux、Git。
- NVIDIA 驱动、CUDA Toolkit、PyTorch CUDA 版本的关系。
- GPU 型号、显存、Compute Capability。
代码实验：
1. 执行 nvidia-smi，查看 GPU 型号、显存、驱动、利用率。
2. 使用 PyTorch 检查 CUDA 是否可用。
3. 写一个 GPU 矩阵乘法测试程序。
4. 记录 GPU 空闲时显存占用和简单计算性能。
阅读资料：CUDA Programming Guide 的基本概念章节。

当天产出： environment.md，记录 GPU、驱动、CUDA、PyTorch、编译器版本