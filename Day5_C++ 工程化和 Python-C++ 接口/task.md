Day 5：C++ 工程化和 Python/C++ 接口

学习内容：
- CMake。
- 编译、链接、静态库、动态库。
- Python 与 C++ 的交互方式。
- pybind11 基础。
- 单元测试。
代码实验：
1. 将 Day 2 的内存池封装为 C++ 库。
2. 使用 pybind11 暴露 Python 接口。
3. 在 Python 中调用 C++ 内存池。
源码阅读：了解 vLLM 的 Python 前端与底层执行模块之间的调用边界。

当天产出： 一个可以从 Python 调用的 C++ 小型模块。