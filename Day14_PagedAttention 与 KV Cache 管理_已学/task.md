Day 14：PagedAttention 与 KV Cache 管理

学习内容
- KV Cache 数据结构、Block Size。
- Logical Block / Physical Block、Block Table、Free Block。
- 引用计数、Prefix Sharing、缓存释放与回收。

论文阅读：精读 PagedAttention 论文的设计与实验部分；理解论文原始设计和当前 vLLM V1 实现的区别。

代码实验：实现教学用的 KV Cache Block Manager 模拟器
1. Block 分配和释放。
2. 多请求申请、资源不足处理。
3. Prefix Sharing 和引用计数。
4. 验证释放后再次分配，以及异常输入下的行为。

源码阅读：KV Cache Manager、Block Pool 等模块及其测试（在对应 tag 下查找）。

产出：`block_manager.py` 和单元测试。
