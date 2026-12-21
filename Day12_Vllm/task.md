Day 12：部署 vLLM

学习内容
- vLLM 的定位、Offline Inference / Online Serving。
- OpenAI Compatible API、Streaming、Sampling Parameters。

代码实验
1. 安装并固定兼容实验室 GPU 的 vLLM 版本。
2. 加载 Day 11 的同一个模型。
3. 使用 `vllm serve` 启动服务。
4. 用 curl 和 Python requests 调用接口。
5. 实现流式输出，记录端到端延迟。

源码阅读：`vllm/entrypoints/cli/`、`vllm/entrypoints/openai/`。

产出：可正常访问的 OpenAI 兼容推理服务及启动脚本。
