Day 11：部署 Hugging Face 模型，建立基准
学习内容
- Transformers 的模型加载与推理流程。
- model.generate() 的执行过程。
- FP16、BF16。
- 模型权重显存和 KV Cache 显存。
代码实验
1. 选择一个 vLLM 支持的 7B/8B Instruct 模型。
2. 使用 Transformers 部署。
3. 记录模型加载时间、首 Token 延迟、生成速度、峰值显存。
4. 测试不同 Prompt 长度。
阅读
- Hugging Face Transformers 的 Generation 文档。
- vLLM 官方 Architecture Overview 的入口部分。
产出： Transformers 单卡推理 Benchmark。