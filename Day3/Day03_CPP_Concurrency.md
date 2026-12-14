# Day 3：C++ 多线程和并发

> AI Infra 学习笔记 · 面向大模型推理 Infra 实习准备
>
> 环境：Linux、C++17、GCC/Clang；只需要 CPU，不需要 GPU 或 CUDA。示例统一使用 `using namespace std;`。

## 目录

- [一、进程、线程、并发与并行](#一进程线程并发与并行)
- [二、std::thread](#二stdthread)
- [三、竞态条件与数据竞争](#三竞态条件与数据竞争)
- [四、mutex 与 RAII 锁](#四mutex-与-raii-锁)
- [五、condition_variable](#五condition_variable)
- [六、atomic 与内存序](#六atomic-与内存序)
- [七、生产者消费者模型](#七生产者消费者模型)
- [八、死锁](#八死锁)
- [九、伪共享](#九伪共享)
- [十、综合实验：mutex 与 atomic 性能对比](#十综合实验mutex-与-atomic-性能对比)
- [十一、与 AI Infra 的联系](#十一与-ai-infra-的联系)
- [十二、学习安排与调试工具](#十二学习安排与调试工具)
- [十三、面试自测与验收](#十三面试自测与验收)

## 学习目标

- 掌握 `std::thread` 的创建、参数传递、等待与生命周期。
- 理解共享内存、数据竞争、互斥锁、条件变量、原子操作。
- 独立实现支持多生产者、多消费者、安全关闭的有界阻塞队列。
- 理解死锁、伪共享及其解决方案，学会进行简单性能实验。
- 建立 CPU 并发编程与大模型推理系统之间的联系。

大模型推理服务不仅包含 GPU 模型计算，还涉及网络请求、预处理、任务调度、内存管理、GPU 任务提交和结果返回。许多 CPU 侧工作可以通过并发组织，从而提高系统吞吐量、降低等待时间。

## 一、进程、线程、并发与并行

### 1. 进程与线程

**进程（Process）** 是操作系统资源分配和隔离的基本单位。**线程（Thread）** 是操作系统执行调度的基本单位。

```text
进程 Process
├── 线程 A：独立栈、寄存器、程序计数器
├── 线程 B：独立栈、寄存器、程序计数器
├── 线程 C：独立栈、寄存器、程序计数器
└── 共享资源：堆、全局变量、静态变量、代码段、文件描述符
```

| 资源 | 是否在线程间共享 |
| --- | --- |
| 堆内存 Heap | 共享 |
| 全局变量、静态变量 | 共享 |
| 代码段 | 共享 |
| 文件描述符 | 共享 |
| 线程栈 | 各自独立 |
| 寄存器上下文、程序计数器 | 各自独立 |
| `thread_local` 对象 | 各线程有自己的实例 |

线程栈独立分配，不代表其他线程绝对无法访问。若将栈上对象地址传给其他线程，只要对象仍存活且访问满足同步要求，其他线程就可以访问它。

### 2. 并发与并行

- **并发（Concurrency）**：多个任务在同一时间段内推进，可以交替执行，也可以同时执行。
- **并行（Parallelism）**：多个任务在同一时刻真正同时执行。

```text
并发：单核交替调度
CPU 0: | A | B | A | B | A | B | → 时间

并行：多核同时工作
CPU 0: | A   A   A   A   A   A | → 时间
CPU 1: | B   B   B   B   B   B | → 时间
```

并发关注任务的组织方式，并行关注计算资源的同时利用。例如 GPU 计算当前批次时，CPU 可以准备下一批请求，实现计算与预处理重叠。

## 二、std::thread

`std::thread` 是 C++11 引入的线程类，位于 `<thread>` 头文件中。

### 1. 创建线程

```cpp
#include <iostream>
#include <thread>
using namespace std;

void worker() {
    cout << "Worker thread running" << endl;
}

int main() {
    thread t(worker);
    t.join();
    cout << "Main thread finished" << endl;
}
```

```bash
g++ main.cpp -o main -std=c++17 -pthread
./main
```

创建 `thread t(worker)` 后，新的执行线程即可开始工作，不需要额外调用 `start()`。

### 2. join、detach 和 joinable

| 接口 | 作用 |
| --- | --- |
| `join()` | 阻塞调用线程，直到目标线程执行结束 |
| `detach()` | 解除线程对象与底层执行线程的关联 |
| `joinable()` | 检查线程对象是否仍关联着一个可等待的线程 |
| `get_id()` | 获取线程 ID |
| `thread::hardware_concurrency()` | 返回硬件支持的并发线程数提示，可能返回 0 |

`join()` 还提供同步保证：子线程执行完成前的操作 happens-before 成功 `join()` 返回后的操作。

```text
主线程：创建 t ── join() 等待 ─────────────→ 继续执行
子线程：       └── worker() ── 执行结束 ──┘
```

`detach()` 后不能通过原线程对象等待其结束。尤其注意引用捕获的局部变量可能先被销毁，导致悬空引用；主进程退出时也不能保证分离线程完成工作。

**如果仍处于 joinable 状态的 `std::thread` 对象被析构，将调用 `std::terminate()`。** 即使底层线程已经执行结束，只要尚未 join 或 detach，线程对象仍可能是 joinable 的。

```cpp
if (t.joinable()) {
    t.join();
}
```

这与 Day 2 的 RAII 思想相关。C++20 的 `std::jthread` 支持析构时请求停止并自动 join，但停止请求需要任务代码配合，并非强制终止线程。

### 3. 参数传递与 Lambda

`std::thread` 默认会对参数进行衰减后的复制或移动。普通引用参数需要使用 `std::ref()`。

```cpp
#include <iostream>
#include <thread>
#include <functional>
using namespace std;

void worker(int id, int value) {
    cout << "Thread " << id << ", value = " << value << endl;
}

void add(int& x) {
    x += 100;
}

int main() {
    thread t1(worker, 1, 100);
    t1.join();

    int value = 0;
    thread t2(add, ref(value));
    t2.join();

    thread t3([&value]() {
        cout << value << endl; // 100
    });
    t3.join();
}
```

| Lambda 捕获 | 含义 |
| --- | --- |
| `[=]` | 默认按值捕获使用到的外部局部变量 |
| `[&]` | 默认按引用捕获 |
| `[value]` | 显式按值捕获 value |
| `[&value]` | 显式按引用捕获 value |
| `[]` | 不捕获外部局部变量 |

按引用捕获时，要同时考虑对象生命周期和并发访问的安全性。上例中 `join()` 保证主线程读取 `value` 时子线程已经结束。

### 4. 创建多个线程

```cpp
#include <iostream>
#include <thread>
#include <vector>
using namespace std;

void worker(int id) {
    cout << "Thread " << id << " running" << endl;
}

int main() {
    vector<thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back(worker, i);
    }
    for (auto& t : threads) {
        t.join();
    }
}
```

执行顺序不确定，多线程输出也可能交错。实际服务中通常不会每个请求都创建一个新线程，而是使用固定数量的工作线程与任务队列构成线程池。

## 三、竞态条件与数据竞争

### 1. 不安全的计数器

实验 `02_data_race.cpp`（故意包含数据竞争）：

```cpp
#include <iostream>
#include <thread>
using namespace std;

int counter = 0;
void worker() {
    for (int i = 0; i < 1000000; ++i) {
        counter++;
    }
}

int main() {
    thread t1(worker), t2(worker);
    t1.join();
    t2.join();
    cout << "counter = " << counter << endl;
}
```

期望值为 2000000，但程序存在未定义行为，实际可能得到错误值，也可能碰巧得到正确值。

### 2. 为什么 counter++ 不安全？

从概念上可以拆成读取、计算和写回三个步骤：

```cpp
int temp = counter;
temp = temp + 1;
counter = temp;
```

假设两个线程分别执行一次自增：

| 步骤 | 线程 A | 线程 B | counter |
| --- | --- | --- | --- |
| 0 | 等待 | 等待 | 0 |
| 1 | 读取 0 | 等待 | 0 |
| 2 | 持有 0 | 读取 0 | 0 |
| 3 | 计算为 1 | 持有 0 | 0 |
| 4 | 持有 1 | 计算为 1 | 0 |
| 5 | 写回 1 | 持有 1 | 1 |
| 6 | 完成 | 写回 1 | 1 |

最终结果为 1 而非 2，称为丢失更新（Lost Update）。这个表仅用于说明一种可能的交错；C++ 数据竞争是未定义行为，实际编译器不受该步骤模型约束。

### 3. Race Condition 与 Data Race

| 概念 | 含义 |
| --- | --- |
| Race Condition（竞态条件） | 程序正确性依赖多个操作的时序 |
| Data Race（数据竞争） | 不同线程进行潜在并发的冲突访问，至少一项非原子，且没有必要的 happens-before 顺序 |

数据竞争导致未定义行为。但消除了数据竞争不代表没有逻辑竞态，例如使用 atomic 先检查余额、再单独扣款，仍可能发生超额扣款。

### 4. 临界区

临界区（Critical Section）是访问共享资源、需要同步保护的代码区域。保护的是共享数据及其不变式，而不是单纯某一行代码。

## 四、mutex 与 RAII 锁

`mutex`（Mutual Exclusion，互斥锁）同一时刻只允许一个线程持有同一把锁。释放锁与随后成功获取同一把锁之间建立同步关系。

### 1. 基础接口

```cpp
#include <mutex>
using namespace std;
mutex mtx;
```

| 接口 | 作用 |
| --- | --- |
| `lock()` | 获取锁，竞争时可能阻塞 |
| `unlock()` | 释放已由当前线程持有的锁 |
| `try_lock()` | 尝试获取锁，不等待锁释放，返回 bool；允许虚假失败 |

手动加锁示例：

```cpp
mtx.lock();
// 修改共享变量
mtx.unlock();
```

如果中间抛出异常或提前 return，可能忘记释放锁。因此工程中通常采用 RAII 封装。

### 2. lock_guard

实验 `03_mutex.cpp`：

```cpp
#include <iostream>
#include <thread>
#include <mutex>
using namespace std;

int counter = 0;
mutex mtx;

void worker() {
    for (int i = 0; i < 1000000; ++i) {
        lock_guard<mutex> lock(mtx);
        counter++;
    }
}

int main() {
    thread t1(worker), t2(worker);
    t1.join();
    t2.join();
    cout << counter << endl; // 2000000
}
```

`lock_guard` 在通常的构造方式下自动加锁，析构时自动解锁，即使作用域因异常或 return 提前退出也能释放锁。

可以模拟一个简单的 RAII 锁类：

```cpp
class MyLockGuard {
private:
    mutex& mtx;
public:
    explicit MyLockGuard(mutex& m) : mtx(m) {
        mtx.lock();
    }
    ~MyLockGuard() { mtx.unlock(); }
    MyLockGuard(const MyLockGuard&) = delete;
    MyLockGuard& operator=(const MyLockGuard&) = delete;
};
```

### 3. unique_lock 与 scoped_lock

`unique_lock` 同样采用 RAII，但更加灵活：

```cpp
unique_lock<mutex> lock(mtx);
// 临界区
lock.unlock();
// 非临界区
lock.lock();
// 再次进入临界区
```

延迟加锁：

```cpp
unique_lock<mutex> lock(mtx, defer_lock);
lock.lock();
```

C++17 的 `scoped_lock` 可以同时管理多把锁，并使用死锁规避算法获取这些锁：

```cpp
scoped_lock lock(mtx1, mtx2);
```

| 特性 | lock_guard | unique_lock | scoped_lock |
| --- | --- | --- | --- |
| 自动解锁 | 支持 | 支持（拥有锁时） | 支持 |
| 手动解锁、重新加锁 | 不支持 | 支持 | 不支持 |
| 延迟加锁 | 不支持 | 支持 | 不支持 |
| 移动所有权 | 不支持 | 支持 | 不支持 |
| 单个对象管理多把锁 | 不支持 | 不支持 | 支持 |
| `condition_variable::wait` | 不支持 | 支持 | 不支持 |
| 引入标准 | C++11 | C++11 | C++17 |

一般简单临界区选 `lock_guard`，条件变量使用 `unique_lock`，同时获取多把锁可使用 `scoped_lock`。

### 4. 锁粒度

不要在不需要锁的耗时计算中长时间持有锁。

```cpp
// 不推荐：计算不依赖共享状态时，锁住了不必要的工作
void worker() {
    lock_guard<mutex> lock(mtx);
    int result = expensive_compute();
    counter += result;
}
```

```cpp
// 改进：计算与更新分离
void worker() {
    int result = expensive_compute();
    {
        lock_guard<mutex> lock(mtx);
        counter += result;
    }
}
```

前提是 `expensive_compute()` 不依赖需要同步的共享可变状态。缩短临界区可以提升并行度，但锁粒度也不是越小越好：过多锁会增加管理成本与死锁风险。

## 五、condition_variable

互斥锁解决“能否安全访问共享状态”，条件变量解决“共享状态是否满足继续执行的条件”。

### 1. 为什么需要条件变量？

消费者发现任务队列为空时，可以不断检查（Busy Waiting），但会占用 CPU；定时 sleep 后重新检查又可能引入额外延迟。条件变量让线程阻塞，直到有必要重新检查共享状态。

| 接口 | 功能 |
| --- | --- |
| `wait()` | 阻塞等待 |
| `wait_for()` | 等待指定时长 |
| `wait_until()` | 等待到指定时间点 |
| `notify_one()` | 通知一个等待线程 |
| `notify_all()` | 通知所有等待线程 |

### 2. 基础实验 `05_condition_variable.cpp`

```cpp
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
using namespace std;

mutex mtx;
condition_variable cv;
bool ready = false;

void consumer() {
    unique_lock<mutex> lock(mtx);
    cv.wait(lock, []() { return ready; });
    cout << "Consumer starts working" << endl;
}

void producer() {
    this_thread::sleep_for(chrono::seconds(2));
    {
        lock_guard<mutex> lock(mtx);
        ready = true;
    }
    cv.notify_one();
}

int main() {
    thread t1(consumer), t2(producer);
    t1.join();
    t2.join();
}
```

### 3. wait 的执行过程

```cpp
cv.wait(lock, []() { return ready; });
```

等价于：

```cpp
while (!ready) {
    cv.wait(lock);
}
```

```text
消费者                         生产者
获取 mutex
检查 ready == false
wait：原子地释放锁并等待
      │                        获取 mutex
      │                        ready = true
      │                        释放 mutex
      │  ←── notify_one() ────  发出通知
重新获取 mutex
重新检查 ready == true
继续执行
```

**等待期间不持有 mutex。** 否则生产者无法获取锁并修改共享状态。被唤醒后必须重新获取锁，才能继续检查条件。`unique_lock` 可以解锁和重新加锁，因此普通的 `condition_variable::wait` 要求使用它。

### 4. 虚假唤醒与丢失通知

虚假唤醒（Spurious Wakeup）：没有对应通知，或者条件尚未满足，等待线程仍然可能醒来。多个消费者竞争时，其他消费者也可能先取走任务。

错误写法：

```cpp
if (tasks.empty()) {
    cv.wait(lock);
}
```

正确写法：

```cpp
while (tasks.empty()) {
    cv.wait(lock);
}
// 或者直接使用谓词版本
cv.wait(lock, [&]() { return !tasks.empty(); });
```

条件变量本身不会积累通知。即使生产者在消费者开始等待之前完成，只要共享条件已经满足，谓词版本就不会错误地睡眠。

**核心：共享状态由 mutex 保护，条件变量只负责通知线程重新检查状态。** 更新谓词时应使用与等待方相同的 mutex，避免检查条件与进入等待之间发生丢失唤醒。

## 六、atomic 与内存序

### 1. 原子计数器

`atomic` 使单个原子对象上的相关操作具有原子性，而非把任意多条语句都变成不可分割的操作。

实验 `04_atomic.cpp`：

```cpp
#include <iostream>
#include <thread>
#include <atomic>
using namespace std;

atomic<int> counter{0};
void worker() {
    for (int i = 0; i < 1000000; ++i) {
        counter++;
    }
}
int main() {
    thread t1(worker), t2(worker);
    t1.join();
    t2.join();
    cout << counter.load() << endl; // 2000000
}
```

原子性并非线程绝对不会被操作系统中断，而是其他线程不能观察到该原子操作的中间状态。原子读-改-写不会发生普通自增的丢失更新问题。

### 2. 常用 API

| 接口 | 含义 |
| --- | --- |
| `x.load()` | 原子读取 |
| `x.store(10)` | 原子写入 |
| `x.exchange(10)` | 写入新值并返回旧值 |
| `x.fetch_add(1)` | 原子加法并返回旧值 |
| `x.fetch_sub(1)` | 原子减法并返回旧值 |
| `x.compare_exchange_weak(expected, desired)` | CAS，允许虚假失败 |
| `x.compare_exchange_strong(expected, desired)` | CAS，不允许虚假失败 |
| `x.is_lock_free()` | 判断对象是否采用无锁实现 |

```cpp
atomic<int> x{10};
int old = x.fetch_add(5);
// old == 10，x.load() == 15
```

### 3. CAS（Compare-And-Swap）

CAS 原子地比较当前值与预期值，匹配时更新为目标值；比较失败时把当前值写回 expected。

```cpp
#include <iostream>
#include <atomic>
using namespace std;

int main() {
    atomic<int> value{10};
    int expected = 10;
    bool success = value.compare_exchange_strong(expected, 20);
    cout << boolalpha << success << endl; // true
    cout << value.load() << endl;       // 20
}
```

| 初始 value | expected | desired | 返回值 | 操作后 value | 操作后 expected |
| --- | --- | --- | --- | --- | --- |
| 10 | 10 | 20 | true | 20 | 10 |
| 10 | 5 | 20 | false | 10 | 10 |

使用 CAS 实现原子自增：

```cpp
atomic<int> counter{0};
void increment() {
    int old = counter.load();
    while (!counter.compare_exchange_weak(old, old + 1)) {
        // 失败后 old 已更新，继续尝试
    }
}
```

简单计数直接使用 `fetch_add()` 更合适。CAS 是无锁数据结构的基础，但复杂算法还需考虑 ABA 问题、对象生命周期和内存回收等。

### 4. Memory Order（内存序）

原子性、可见性与操作顺序是不同的问题。C++ 内存模型通过内存序定义原子操作的排序与同步约束。

| 内存序 | 作用 |
| --- | --- |
| `memory_order_relaxed` | 只提供该原子操作的原子性与相关修改顺序，不建立其他内存访问的同步关系 |
| `memory_order_acquire` | 获取语义，通常用于读取已经发布的状态 |
| `memory_order_release` | 释放语义，通常用于发布之前的修改 |
| `memory_order_acq_rel` | 同时具有 acquire 和 release 语义，适合读-改-写操作 |
| `memory_order_seq_cst` | 默认内存序，并对 seq_cst 操作提供单一全局顺序 |

#### 场景 A：单纯统计请求数

```cpp
atomic<int> request_count{0};
void handle_request() {
    request_count.fetch_add(1, memory_order_relaxed);
}
```

如果计数器仅用于统计，不负责发布其他共享数据，relaxed 通常足够。

#### 场景 B：发布数据（Acquire / Release）

```cpp
#include <iostream>
#include <thread>
#include <atomic>
using namespace std;

int shared_data = 0;
atomic<bool> ready{false};

void producer() {
    shared_data = 100;
    ready.store(true, memory_order_release);
}

void consumer() {
    while (!ready.load(memory_order_acquire)) {
        this_thread::yield();
    }
    cout << shared_data << endl; // 100
}

int main() {
    thread t1(producer), t2(consumer);
    t1.join();
    t2.join();
}
```

```text
生产者                         消费者
shared_data = 100
     ↓
ready.store(true, release) ──→ ready.load(acquire) == true
              synchronizes-with             ↓
                                        读取 shared_data
```

当 acquire 读取到对应 release 写入的值时，两者建立 synchronizes-with 关系，结合线程内执行顺序形成 happens-before，消费者可以安全读取 `shared_data`。

本例是一次性数据发布，生产者不会在发布后继续无同步地修改 shared_data。忙等待仅用于解释内存序，长时间等待通常使用条件变量等阻塞机制。

### 5. atomic 与 mutex 的区别

| 对比 | mutex | atomic |
| --- | --- | --- |
| 保护范围 | 临界区 | 原子对象的操作 |
| 多变量不变式 | 容易表达 | 需要额外算法 |
| 是否可能阻塞 | 是 | 取决于实现和算法 |
| 典型用途 | 容器、队列、复杂共享状态 | 计数器、标志位、简单状态 |

atomic 不一定比 mutex 快。多个核心频繁写同一个原子变量，也会导致缓存行竞争，并且 C++ 不保证所有 `atomic<T>` 都是无锁的。

### 6. 原子操作的组合不一定是原子的

```cpp
atomic<int> balance{100};
void withdraw() {
    if (balance.load() >= 80) {
        balance.fetch_sub(80);
    }
}
```

如果两个线程都先读取到 100，再分别扣除 80，最终余额变为 -60。每个操作都是原子的，但整体逻辑存在竞态。可以用 mutex 保护检查和更新，或使用 CAS 循环：

```cpp
bool withdraw_safe() {
    int old = balance.load();
    while (old >= 80) {
        if (balance.compare_exchange_weak(old, old - 80)) {
            return true;
        }
    }
    return false;
}
```

## 七、生产者消费者模型

### 1. 基本架构

```text
Producer A ─┐                         ┌─ Consumer A
Producer B ─┼─→ [线程安全任务队列] ──→├─ Consumer B
Producer C ─┘       push / pop         └─ Consumer C
```

生产者负责生成任务，消费者负责取出并执行任务。队列将任务生产与执行解耦，使二者可以按照不同速度运行。

有界阻塞队列（Bounded Blocking Queue）：

- 队列为空：消费者等待 `not_empty`。
- 队列已满：生产者等待 `not_full`。
- 有任务入队：唤醒消费者。
- 有任务出队：唤醒生产者。
- 队列关闭：停止接受新任务，消费者继续清空已有任务后退出。

容量限制是一种简单的背压（Backpressure）机制，防止请求无限积累导致资源耗尽。

### 2. 完整实现 `06_blocking_queue.cpp`

```cpp
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <utility>
#include <functional>
#include <cstddef>
using namespace std;

template<typename T>
class BlockingQueue {
private:
    queue<T> tasks;
    mutex mtx;
    condition_variable not_empty;
    condition_variable not_full;
    size_t capacity;
    bool closed = false;

public:
    explicit BlockingQueue(size_t cap) : capacity(cap) {
        if (cap == 0) {
            throw invalid_argument("capacity must be positive");
        }
    }

    bool push(T task) {
        unique_lock<mutex> lock(mtx);
        not_full.wait(lock, [this]() {
            return tasks.size() < capacity || closed;
        });
        if (closed) {
            return false;
        }
        tasks.push(move(task));
        lock.unlock();
        not_empty.notify_one();
        return true;
    }

    bool pop(T& task) {
        unique_lock<mutex> lock(mtx);
        not_empty.wait(lock, [this]() {
            return !tasks.empty() || closed;
        });
        if (tasks.empty()) {
            return false;
        }
        task = move(tasks.front());
        tasks.pop();
        lock.unlock();
        not_full.notify_one();
        return true;
    }

    void close() {
        {
            lock_guard<mutex> lock(mtx);
            closed = true;
        }
        not_empty.notify_all();
        not_full.notify_all();
    }
};

mutex print_mtx;

void producer(BlockingQueue<int>& q, int id) {
    for (int i = 0; i < 5; ++i) {
        int task = id * 100 + i;
        if (!q.push(task)) {
            return;
        }
        {
            lock_guard<mutex> lock(print_mtx);
            cout << "Producer " << id << " produces " << task << endl;
        }
    }
}

void consumer(BlockingQueue<int>& q, int id) {
    int task;
    while (q.pop(task)) {
        {
            lock_guard<mutex> lock(print_mtx);
            cout << "Consumer " << id << " processes " << task << endl;
        }
        // 模拟耗时任务：执行时不持有队列锁
        this_thread::sleep_for(chrono::milliseconds(100));
    }
}

int main() {
    BlockingQueue<int> q(3);
    vector<thread> producers, consumers;

    for (int i = 0; i < 2; ++i) {
        consumers.emplace_back(consumer, ref(q), i);
    }
    for (int i = 0; i < 2; ++i) {
        producers.emplace_back(producer, ref(q), i);
    }

    for (auto& t : producers) {
        t.join();
    }
    q.close();
    for (auto& t : consumers) {
        t.join();
    }
    cout << "All tasks finished" << endl;
}
```

```bash
g++ 06_blocking_queue.cpp -o blocking_queue -std=c++17 -O2 -pthread
./blocking_queue
```

本例是教学实现，针对 int 等简单任务类型。通用生产级队列还需考虑可能抛出异常的移动操作、内存分配失败、线程创建失败后的清理等问题。队列销毁前必须确保所有使用它的线程已经结束。日志在入队后打印，因此某条消费日志可能先于对应生产日志出现，这不代表队列顺序错误。

### 3. 关键设计

**为什么使用两种条件变量？** 生产者和消费者等待的条件不同，分别通知可以减少无关线程的唤醒。

**为什么先 unlock 再 notify？** 减少被唤醒线程立即因同一把锁仍被持有而再次等待的可能。持锁 notify 也可以正确，具体性能依赖实现。

**为什么需要 close？** 如果生产者全部退出，消费者可能永远等待空队列。关闭标志是退出谓词的一部分。

**为什么 close 使用 notify_all？** 可能有多个生产者、消费者阻塞，都需要重新检查关闭状态。

**为什么执行任务时不持有队列锁？** 队列锁只保护队列状态，实际执行任务应在锁外，避免消费者串行工作。

### 4. 与线程池的关系

```text
submit(task) → BlockingQueue<function<void()>>
                    ├── Worker 0: pop → execute → pop ...
                    ├── Worker 1: pop → execute → pop ...
                    └── Worker 2: pop → execute → pop ...
```

将任务类型换为 `function<void()>`，消费者核心循环为：

```cpp
function<void()> task;
while (q.pop(task)) {
    task();
}
```

这已经具备简易线程池的核心结构。完整线程池还需要任务提交接口、异常处理、返回值（如 `future` 和 `packaged_task`）、线程生命周期及关闭策略。

## 八、死锁

死锁（Deadlock）是多个线程互相等待对方所持有的资源，导致相关线程无法继续推进。

### 1. 复现死锁 `07_deadlock.cpp`

```cpp
#include <iostream>
#include <thread>
#include <mutex>
#include <chrono>
using namespace std;

mutex mtx1, mtx2;

void worker1() {
    lock_guard<mutex> lock1(mtx1);
    this_thread::sleep_for(chrono::milliseconds(100));
    lock_guard<mutex> lock2(mtx2);
    cout << "Worker 1 finished" << endl;
}

void worker2() {
    lock_guard<mutex> lock2(mtx2);
    this_thread::sleep_for(chrono::milliseconds(100));
    lock_guard<mutex> lock1(mtx1);
    cout << "Worker 2 finished" << endl;
}

int main() {
    thread t1(worker1), t2(worker2);
    t1.join();
    t2.join();
}
```

```text
线程 A 持有 mutex 1 ──等待──→ mutex 2（线程 B 持有）
线程 B 持有 mutex 2 ──等待──→ mutex 1（线程 A 持有）
                         循环等待
```

该代码很容易出现死锁，但是否复现取决于实际调度。可使用 `Ctrl+C` 或 `timeout 3s ./deadlock` 结束实验。

### 2. 死锁的四个必要条件

| 条件 | 含义 |
| --- | --- |
| 互斥 | 同一资源不能被多个线程同时独占 |
| 请求并保持 | 持有已有资源，同时请求其他资源 |
| 不可剥夺 | 已获取资源不能被其他线程强制夺走 |
| 循环等待 | 多个线程形成环形资源等待关系 |

对于经典资源死锁模型，破坏任意一个必要条件即可预防这类死锁。

### 3. 解决方法

方法一：固定加锁顺序。

```cpp
void worker1() {
    lock_guard<mutex> lock1(mtx1);
    lock_guard<mutex> lock2(mtx2);
    // 执行任务
}
void worker2() {
    lock_guard<mutex> lock1(mtx1);
    lock_guard<mutex> lock2(mtx2);
    // 执行任务
}
```

方法二：使用 C++17 `scoped_lock`。

```cpp
void worker1() {
    scoped_lock lock(mtx1, mtx2);
    // 执行任务
}
void worker2() {
    scoped_lock lock(mtx2, mtx1);
    // 执行任务
}
```

它对本例的多锁获取使用死锁规避算法，但不能保证整个程序绝对没有死锁。方法三：减少锁嵌套，避免持锁调用未知的回调函数或长时间阻塞的函数。

### 4. RAII 能否解决死锁？

不能。RAII 只能保证正常离开作用域或异常退出时释放锁；如果线程已陷入循环等待，可能永远无法执行到析构函数。

### 5. 死锁、活锁与饥饿

| 概念 | 表现 |
| --- | --- |
| Deadlock（死锁） | 线程互相等待，没有进展 |
| Livelock（活锁） | 线程不断执行操作，但任务没有实质进展 |
| Starvation（饥饿） | 其他线程可以推进，某个线程长期得不到资源 |

例如两个线程不断通过 `try_lock()` 获取资源，又不断因冲突而释放，可能产生活锁。标准 mutex 不保证严格 FIFO 公平性。

## 九、伪共享

### 1. CPU Cache 与 Cache Line

典型多核 CPU 缓存结构如下，实际共享方式因 CPU 而异：

```text
Core 0             Core 1
  │                  │
L1 Cache           L1 Cache
  │                  │
L2 Cache           L2 Cache
  └────────┬─────────┘
       Shared L3 Cache
              │
             RAM
```

CPU Cache 通常按照缓存行（Cache Line）管理。在常见 x86-64 CPU 上缓存行通常为 64 字节。

```cpp
alignas(64) int a[16];
```

若 `int` 为 4 字节且缓存行为 64 字节，整个数组可以完整放在一个缓存行中。访问 `a[0]` 时也可能加载相邻元素，体现空间局部性（Spatial Locality）。

### 2. 什么是伪共享（False Sharing）？

```cpp
struct Counter {
    atomic<int> a{0};
    atomic<int> b{0};
};
Counter counter;
```

线程 A 不断修改 `a`，线程 B 不断修改 `b`。两个变量逻辑上独立，但可能位于同一条缓存行中。

```text
Core 0 / Thread A                 Core 1 / Thread B
   修改 a                             修改 b
      │                                  │
本地 Cache Line [a | b | ...] ↔ 本地 Cache Line [a | b | ...]
                  缓存行所有权反复转移
```

CPU 缓存一致性协议通常以缓存行为单位协调写入权限，而不是以变量为单位。

- Core 0 修改 a，需要取得所在缓存行的写权限，可能使 Core 1 的副本失效。
- Core 1 修改 b，也需要取得同一缓存行的写权限，可能使 Core 0 的副本失效。
- 两个核心交替修改时，产生 Cache Line Ping-Pong（缓存行乒乓效应）。

这种性能问题叫伪共享：逻辑上没有共享同一个变量，但硬件层面共享缓存行。它本身不一定造成数据竞争，而主要影响性能。即使两个变量都是 relaxed atomic，伪共享仍然可能存在。

### 3. MESI 缓存一致性协议

| 状态 | 全称 | 含义 |
| --- | --- | --- |
| M | Modified | 已修改，内容比下层内存更新 |
| E | Exclusive | 当前核心独占，内容未修改 |
| S | Shared | 多个核心可能有有效副本 |
| I | Invalid | 当前缓存行无效 |

当核心写入共享缓存行时，需要通过一致性机制获得独占写权限。现代处理器可能采用 MESI 的变体或其他协议，以上是简化模型。

### 4. 使用对齐和填充解决伪共享

```cpp
struct Counter {
    alignas(64) atomic<int> a{0};
    alignas(64) atomic<int> b{0};
};
```

```text
优化前：[ a | b | ................. ]  Cache Line 0
优化后：[ a | ..................... ]  Cache Line 0
        [ b | ..................... ]  Cache Line 1
```

特别注意，以下写法只保证整个结构体的起始地址对齐，不能保证成员分布在不同缓存行：

```cpp
struct alignas(64) Counter {
    atomic<int> a{0};
    atomic<int> b{0};
};
```

也可以将每个线程的计数器封装为独立对齐结构体。C++17 在标准库支持时提供 `<new>` 中的 `std::hardware_destructive_interference_size`，可用作减少破坏性缓存干扰的建议间距。64 字节只是针对常见硬件的假设，过度填充也会增加内存占用。

### 5. 完整实验 `08_false_sharing.cpp`

```cpp
#include <iostream>
#include <thread>
#include <atomic>
#include <chrono>
using namespace std;
using namespace chrono;

constexpr int N = 10000000;

// 假设目标 CPU 缓存行为 64B
struct alignas(64) SharedCounter {
    atomic<long long> a{0};
    atomic<long long> b{0};
};

struct PaddedCounter {
    alignas(64) atomic<long long> a{0};
    alignas(64) atomic<long long> b{0};
};

template<typename T>
double benchmark(T& counter) {
    counter.a.store(0);
    counter.b.store(0);
    auto start = steady_clock::now();

    thread t1([&]() {
        for (int i = 0; i < N; ++i) {
            counter.a.fetch_add(1, memory_order_relaxed);
        }
    });
    thread t2([&]() {
        for (int i = 0; i < N; ++i) {
            counter.b.fetch_add(1, memory_order_relaxed);
        }
    });

    t1.join();
    t2.join();
    auto end = steady_clock::now();
    return duration<double, milli>(end - start).count();
}

int main() {
    SharedCounter shared;
    PaddedCounter padded;

    cout << "SharedCounter size: " << sizeof(SharedCounter) << endl;
    cout << "PaddedCounter size: " << sizeof(PaddedCounter) << endl;
    cout << "Shared member addresses: " << &shared.a << " " << &shared.b << endl;
    cout << "Padded member addresses: " << &padded.a << " " << &padded.b << endl;

    for (int i = 0; i < 5; ++i) {
        double t1, t2;
        // 交替测试顺序，减少固定顺序的影响
        if (i % 2 == 0) {
            t1 = benchmark(shared);
            t2 = benchmark(padded);
        } else {
            t2 = benchmark(padded);
            t1 = benchmark(shared);
        }
        cout << "\nRound " << i + 1 << endl;
        cout << "False sharing: " << t1 << " ms" << endl;
        cout << "Padded: " << t2 << " ms" << endl;
        cout << "Speedup: " << t1 / t2 << "x" << endl;
    }
}
```

```bash
g++ 08_false_sharing.cpp -o false_sharing -std=c++17 -O3 -pthread
./false_sharing
```

以下是示意数据，而非真实测量结果：

| 方案 | 耗时（示例） |
| --- | ---: |
| 存在伪共享 | 620 ms |
| 独立缓存行 | 75 ms |
| 示例加速比 | 8.27x |

实际性能取决于 CPU 架构、线程调度、核心拓扑、负载及编译器。若没有明显差异，不代表代码一定有误。也要确认变量实际地址和缓存行大小。

### 6. Linux 性能分析工具

```bash
# 查看 CPU 拓扑
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE

# 查看 L1 数据缓存行大小
getconf LEVEL1_DCACHE_LINESIZE

# 限制进程和线程可以使用的 CPU 集合
# 0,2 是示例，需根据 lscpu 输出和进程可用 CPU 选择
taskset -c 0,2 ./false_sharing

# 常规性能计数器
perf stat ./false_sharing

# 在硬件和权限支持时分析缓存行竞争
perf c2c record -- ./false_sharing
perf c2c report
```

推荐选择同一个 Socket 中的不同物理核心进行对比。`taskset` 仅限制可用 CPU 集合，不保证两个线程分别绑定不同核心；严谨实验可用 Linux `pthread_setaffinity_np` 对每个线程单独绑核，并使用起跑同步、预热、多轮测试以及中位数统计。共享服务器上的负载和 NUMA 拓扑也会影响结果。

## 十、综合实验：mutex 与 atomic 性能对比

### 1. 实验目的

比较共享状态的不同更新方式：

| 方案 | 实现 |
| --- | --- |
| Mutex | 每次自增都获取锁 |
| Atomic SeqCst | 使用默认内存序的原子自增 |
| Atomic Relaxed | 使用 relaxed 原子自增 |
| Local Counter | 线程独立计数，最后合并 |

### 2. 完整代码 `09_benchmark.cpp`

```cpp
#include <iostream>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <chrono>
#include <functional>
#include <string>
using namespace std;
using namespace chrono;

constexpr int NUM_THREADS = 4;
constexpr int N = 2000000;
long long mutex_counter = 0;
atomic<long long> atomic_counter{0};
mutex mtx;

void benchmark(const string& name,
               function<void(int)> worker,
               function<long long()> get_result) {
    auto start = steady_clock::now();
    vector<thread> threads;
    for (int i = 0; i < NUM_THREADS; ++i) {
        threads.emplace_back(worker, i);
    }
    for (auto& t : threads) {
        t.join();
    }
    auto end = steady_clock::now();
    double ms = duration<double, milli>(end - start).count();
    cout << name << ": " << ms << " ms"
         << ", result = " << get_result() << endl;
}

int main() {
    benchmark("Mutex", [](int) {
        for (int i = 0; i < N; ++i) {
            lock_guard<mutex> lock(mtx);
            mutex_counter++;
        }
    }, []() { return mutex_counter; });

    atomic_counter.store(0);
    benchmark("Atomic SeqCst", [](int) {
        for (int i = 0; i < N; ++i) {
            atomic_counter.fetch_add(1);
        }
    }, []() { return atomic_counter.load(); });

    atomic_counter.store(0);
    benchmark("Atomic Relaxed", [](int) {
        for (int i = 0; i < N; ++i) {
            atomic_counter.fetch_add(1, memory_order_relaxed);
        }
    }, []() { return atomic_counter.load(); });

    mutex_counter = 0;
    benchmark("Local Counter", [](int) {
        long long local = 0;
        for (int i = 0; i < N; ++i) {
            local++;
        }
        lock_guard<mutex> lock(mtx);
        mutex_counter += local;
    }, []() { return mutex_counter; });
}
```

```bash
g++ 09_benchmark.cpp -o benchmark -std=c++17 -O3 -pthread
./benchmark
```

四种正确实现的结果都应为 `8000000`。通常 Mutex 的竞争开销较大，Atomic 减少部分同步开销，Local Counter 显著减少共享变量更新次数。

### 3. 分析 Benchmark 的局限

- 在 x86 上，`fetch_add()` 的 seq_cst 和 relaxed 可能编译成相同的原子指令，因此不一定有性能差异。
- `-O3` 下，Local Counter 的固定次数自增循环可能直接被编译器折叠为一次赋值。它展示了局部聚合的思想，但不能用来精确衡量单次自增成本。
- 当前计时包含线程创建和 join 开销，固定顺序也可能引入偏差。严谨实验应复用线程、同步起跑、交替测试并报告多轮中位数。
- 增加线程数不一定提高性能。共享缓存行、锁竞争、调度和 NUMA 都可能限制扩展性。

### 4. 线程本地聚合（thread_local）

高性能并发设计的一个核心思想：**尽量将共享状态转换为线程私有状态，减少同步次数，最后聚合。**

例如每处理一个请求就做一次全局原子更新：

```cpp
global_count.fetch_add(1, memory_order_relaxed);
```

可以改成批量更新：

```cpp
atomic<long long> global_count{0};
thread_local int local_count = 0;

void flush_count() {
    global_count.fetch_add(local_count, memory_order_relaxed);
    local_count = 0;
}

void handle_request() {
    ++local_count;
    if (local_count >= 1024) {
        flush_count();
    }
}
```

实际工程需要在线程退出前由该线程刷新剩余计数，并权衡统计数据的实时性。这个思路也常用于内存分配器、日志系统、指标监控等基础设施。

## 十一、与 AI Infra 的联系

下面是通用推理系统的简化概念架构，并不是 vLLM 的实际线程拓扑：

```text
客户端并发请求
      │
CPU 请求处理 / Tokenization / Worker
      │
Request Queue（生产者消费者、背压）
      │
Scheduler ───── KV Cache Manager
调度与批处理       Block 分配、释放、元数据
      │
GPU Model Execution
Prefill / Decode / CUDA Kernel / CUDA Stream
      │
结果返回
```

| 知识 | 典型应用 |
| --- | --- |
| `std::thread` | CPU Worker、后台任务线程 |
| `mutex` | 共享任务队列、内存池同步保护 |
| `condition_variable` | 线程池、任务等待与唤醒 |
| `atomic` | 请求计数、引用计数、状态标志 |
| CAS | 无锁队列、无锁资源管理结构 |
| 生产者消费者 | 请求接收与推理执行解耦 |
| 背压 | 限制积压请求、保护系统资源 |
| 死锁 | 多资源管理和复杂同步逻辑 |
| 伪共享 | 计数器、分配器、元数据性能优化 |
| 锁粒度 | 减少调度及资源管理竞争 |
| `thread_local` | 线程本地缓存、局部统计、内存池 |

实际推理框架可能使用进程、异步事件循环、RPC 或串行拥有共享状态等设计，不一定直接使用 C++ mutex 来保护每一类资源。阅读具体源码时需要区分通用并发概念与框架实现。

CPU 的 `std::thread`、mutex、condition_variable 与 CUDA Kernel 的线程同步属于不同层面，不能直接替换。后续学习 CUDA Stream、GPU Kernel、异步执行时，再深入 CPU 和 GPU 的协同工作。

## 十二、学习安排与调试工具

### 1. 今日安排（约 5 小时）

| 时间 | 内容 | 实践 |
| --- | --- | --- |
| 30 分钟 | 线程、并发与并行 | 创建多个线程 |
| 40 分钟 | 数据竞争、mutex、RAII 锁 | 修复 counter++ |
| 40 分钟 | atomic、CAS、基础内存序 | 实现原子计数器 |
| 40 分钟 | condition_variable | 实现等待与通知 |
| 60 分钟 | 生产者消费者 | 独立实现 BlockingQueue |
| 30 分钟 | 死锁 | 复现并修复死锁 |
| 40 分钟 | Cache Line、伪共享 | 运行性能实验 |
| 20 分钟 | 面试复盘 | 总结关键知识 |

总计 300 分钟。今天优先掌握基础同步原语与工程实践，不要求立即深入无锁数据结构、汇编或操作系统内核实现。

### 2. 推荐目录

```text
InfraLearning/
└── Day03/
    ├── 01_thread_basic.cpp
    ├── 02_data_race.cpp
    ├── 03_mutex.cpp
    ├── 04_atomic.cpp
    ├── 05_condition_variable.cpp
    ├── 06_blocking_queue.cpp
    ├── 07_deadlock.cpp
    ├── 08_false_sharing.cpp
    ├── 09_benchmark.cpp
    └── README.md
```

### 3. ThreadSanitizer（TSan）检测数据竞争

```bash
g++ 02_data_race.cpp -std=c++17 -g -O1 -pthread \
    -fsanitize=thread -o data_race
./data_race
```

在环境支持 TSan 的情况下，它可以检测运行期间发生的数据竞争，并输出相关线程的调用栈。没有报告不等于程序绝对正确，测试仍应覆盖多种执行路径。TSan 会引入额外开销，不应使用开启 TSan 的程序做正式性能对比。

### 4. 延伸阅读（可选）

- C++ 标准库参考资料：cppreference 的 `std::thread`、`std::mutex`、`std::condition_variable`、`std::atomic` 与 `std::memory_order` 条目。
- 《C++ Concurrency in Action》：可优先学习线程管理、共享数据保护、同步操作和 C++ 内存模型章节。
- Linux 工具：`man perf-stat`、`man perf-c2c`、`man taskset`。

## 十三、面试自测与验收

建议先尝试独立回答，再展开参考答案。

<details>
<summary>1. 进程和线程有什么区别？</summary>

进程提供资源分配与隔离，线程是执行调度单位。同进程线程共享地址空间，但有各自的栈与执行上下文。
</details>

<details>
<summary>2. 并发和并行有什么区别？</summary>

并发关注多个任务在同一时间段内推进，并行关注多个任务在同一时刻执行。
</details>

<details>
<summary>3. join() 和 detach() 有什么区别？</summary>

join 等待目标线程结束并提供同步保证；detach 解除线程对象与底层执行线程的关联，之后不能通过该对象等待线程。仍然 joinable 的 thread 析构时会触发 terminate。
</details>

<details>
<summary>4. 为什么 counter++ 不是线程安全的？</summary>

普通自增没有原子性保证。多线程冲突访问可能产生丢失更新；在 C++ 中构成数据竞争时属于未定义行为。
</details>

<details>
<summary>5. lock_guard 和 unique_lock 有什么区别？</summary>

都通过 RAII 管理锁，但 unique_lock 支持手动解锁、重新加锁、延迟加锁和移动所有权，也可用于 condition_variable。
</details>

<details>
<summary>6. condition_variable 为什么需要 unique_lock？</summary>

普通 condition_variable::wait 需要在等待时释放互斥锁，被唤醒后重新获取锁。unique_lock 支持这种操作。
</details>

<details>
<summary>7. 为什么条件变量需要使用 while 或谓词？</summary>

为了处理虚假唤醒，以及其他线程已经改变共享状态的情况。通知不等于条件已经满足。
</details>

<details>
<summary>8. atomic 和 mutex 有什么区别？</summary>

atomic 保证原子对象操作的原子性，mutex 可以保护复杂临界区以及多变量不变式。atomic 不一定无锁，也不一定更快。
</details>

<details>
<summary>9. 什么是 CAS？</summary>

原子地比较当前值与预期值，匹配则修改，失败则把当前值写回 expected。weak 版本允许虚假失败，通常配合循环。
</details>

<details>
<summary>10. 死锁的四个必要条件是什么？</summary>

互斥、请求并保持、不可剥夺、循环等待。可通过统一加锁顺序等方法规避经典资源死锁。
</details>

<details>
<summary>11. 什么是伪共享？如何解决？</summary>

多个核心频繁修改同一缓存行中的不同变量，产生缓存一致性竞争。可通过对齐、填充、线程本地数据减少竞争。
</details>

<details>
<summary>12. 如何实现线程池？</summary>

创建固定数量的工作线程，配合线程安全任务队列、条件变量和关闭机制，让线程不断获取并执行任务。生产级设计还需处理异常和返回值。
</details>

### 学习验收 Checklist

- [ ] 能独立创建、传参、join 多个线程，并解释对象生命周期。
- [ ] 能解释数据竞争与竞态条件的区别，并用 mutex/atomic 修复计数器。
- [ ] 能解释 RAII 锁、unique_lock、条件变量的等待和唤醒过程。
- [ ] 能独立写出 CAS 循环，理解 relaxed 与 acquire/release 的基本用途。
- [ ] 不看参考代码，独立实现支持多生产者、多消费者、容量限制及安全关闭的 BlockingQueue。
- [ ] 能构造并修复死锁，解释死锁的四个必要条件。
- [ ] 完成伪共享实验，能够解释对齐为什么影响性能。
- [ ] 完成 mutex/atomic/local counter 性能对比，记录实验环境和真实耗时。
- [ ] 能说明上述知识在推理 Infra CPU 侧的应用。
- [ ] 进阶：基于 BlockingQueue 实现一个简单线程池。

---

**Day 3 核心成果：独立实现正确的线程安全阻塞队列，并能解释每一把锁、每一次等待和每一次通知。先保证正确性，再优化性能。**
