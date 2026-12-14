Day 3：C++ 多线程和并发

学习内容：
- std::thread。
- mutex、condition_variable。
- atomic。
- 生产者消费者模型。
- 死锁、竞态条件、伪共享。
代码实验：
1. 实现线程安全队列。
2. 实现简单线程池。
3. 用 1、2、4、8 个线程执行任务，观察性能变化。
源码阅读：观察 vLLM V1 的 Engine Core 和 API Server 如何划分进程职责。

当天产出： 一个支持多生产者、多消费者的线程池 Demo。