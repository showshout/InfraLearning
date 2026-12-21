Day 19：量化与推理精度

学习内容
- 权重量化与 KV Cache 量化的区别。
- FP16/BF16、INT8/INT4、AWQ/GPTQ、FP8 KV Cache。
- 量化误差、GPU 与 Kernel 支持限制。

代码实验
1. 根据 GPU 和模型兼容性选择一种可用量化模型。
2. 对比相同基础模型的原始精度与量化精度。
3. 测量权重/运行时显存、吞吐、TTFT、TPOT。
4. 用固定样本进行输出质量对比，注明样本数量和评价局限。

阅读：vLLM Quantization 与对应模型说明；有时间选读相应 AWQ/GPTQ 论文。

产出：量化性能和精度对比报告。
