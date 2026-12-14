# C++ 核心基础：面向 AI Infra / 推理 Infra 的学习笔记

> 适用对象：掌握 C++ 基础语法、能够完成算法题，熟悉 Python /
> PyTorch，希望进入 AI Infra，尤其是推理 Infra、CUDA
> 算子开发和推理引擎方向的学习者。\
> 建议标准：C++17。\
> 学习目标：理解内存、对象生命周期、资源所有权和数据访问性能，为
> CUDA、PyTorch C++ 扩展、vLLM、PagedAttention 等后续学习打基础。

------------------------------------------------------------------------

## 目录

1.  [指针、引用与对象生命周期](#1-指针引用与对象生命周期)
2.  [栈与堆](#2-栈与堆)
3.  [RAII：资源获取即初始化](#3-raii资源获取即初始化)
4.  [移动语义](#4-移动语义)
5.  [智能指针：unique_ptr、shared_ptr、weak_ptr](#5-智能指针unique_ptrshared_ptrweak_ptr)
6.  [内存对齐](#6-内存对齐)
7.  [缓存局部性](#7-缓存局部性)
8.  [与 AI Infra 的联系](#8-与-ai-infra-的联系)
9.  [代码实验](#9-代码实验)
10. [面试自测题](#10-面试自测题)
11. [推荐资料](#11-推荐资料)

------------------------------------------------------------------------

# 1. 指针、引用与对象生命周期

## 1.1 指针（Pointer）

指针是一个变量，它保存另一个对象的内存地址。

``` cpp
int a = 10;
int* p = &a;

std::cout << a << '\n';   // a 的值
std::cout << &a << '\n';  // a 的地址
std::cout << p << '\n';   // p 保存的地址，也就是 a 的地址
std::cout << *p << '\n';  // 解引用，访问 p 指向的对象
```

假设 `a` 位于地址 `0x1000`，而指针变量 `p` 自己位于 `0x2000`：

-   `a`：对象的值，10。
-   `&a`：对象 `a` 的地址，`0x1000`。
-   `p`：指针变量中保存的地址，`0x1000`。
-   `*p`：通过地址访问对象，结果为 10。
-   `&p`：指针变量自身的地址，`0x2000`。

通过指针修改原对象：

``` cpp
*p = 20;
std::cout << a << '\n';  // 20
```

这不是修改一个副本，而是通过地址访问并修改原来的对象。

### 指针运算

``` cpp
float arr[4] = {1.0f, 2.0f, 3.0f, 4.0f};
float* p = arr;

std::cout << *p << '\n';       // 1.0
std::cout << *(p + 1) << '\n'; // 2.0
std::cout << *(p + 2) << '\n'; // 3.0
```

指针加法会按照所指向类型的大小移动，而不是简单增加一个字节：

\[
`\operatorname{addr}`{=tex}(p+i)=`\operatorname{addr}`{=tex}(p)+i`\times`{=tex}`\operatorname{sizeof}`{=tex}(T)
\]

如果 `float` 占 4 字节，那么 `p + 1` 对应的地址比 `p` 大 4 字节。

注意：指针运算通常只能在同一个数组对象及其尾后位置范围内进行。尾后指针可以形成，但不能解引用。

### const 与指针

  写法                     能否修改目标对象   能否改变指向
  ---------------------- ------------------ --------------
  `const int* p`                         否             是
  `int* const p`                         是             否
  `const int* const p`                   否             否

例如：

``` cpp
const int* p1 = &a;  // 不能通过 p1 修改 a
int* const p2 = &a;  // p2 不能改指向，但可以通过 p2 修改 a
const int* const p3 = &a; // 两者都不允许
```

### AI Infra 中的应用：Tensor 地址计算

一个形状为 `[batch, seq_len, hidden_size]` 的连续
Tensor，可以用一维指针访问：

``` cpp
float* data = /* Tensor 底层数据指针 */;

float value = data[
    b * seq_len * hidden_size +
    s * hidden_size +
    h
];
```

这就是多维 Tensor 到一维内存地址的映射。后续学习 Tensor Stride、CUDA
Kernel、KV Cache 时会反复遇到。

------------------------------------------------------------------------

## 1.2 引用（Reference）

引用是已有对象的别名：

``` cpp
int a = 10;
int& ref = a;

ref = 20;
std::cout << a << '\n'; // 20
```

`ref` 和 `a` 指代同一个对象。

### 指针与引用的区别

  -------------------------------------------------------------------------------------------
  特性                    指针                               引用
  ----------------------- ---------------------------------- --------------------------------
  是否必须初始化          否                                 是

  是否可以为空            可以是 `nullptr`                   合法引用必须绑定有效对象或函数

  是否可以重新绑定        可以                               不可以

  是否需要显式解引用      通常需要 `*`                       不需要

  是否支持指针运算        支持（受规则限制）                 不支持

  常见用途                底层内存访问、可选对象、资源接口   参数传递、表达必需存在的对象
  -------------------------------------------------------------------------------------------

特别注意：

``` cpp
int a = 10;
int b = 20;

int& ref = a;
ref = b;
```

这不是让 `ref` 重新绑定到 `b`，而是把 `b` 的值赋给
`a`。引用一旦初始化，就不能重新绑定。

### 为什么函数参数常用引用？

``` cpp
void process(std::vector<float> data);        // 按值传递，通常会拷贝
void inspect(const std::vector<float>& data); // 只读引用，不拷贝 vector 元素
void modify(std::vector<float>& data);         // 可修改引用
```

大型容器按值传递可能造成大量数据复制。`const T&` 常用于只读访问，`T&`
常用于需要修改调用方对象的场景。

PyTorch C++ 接口中可能看到：

``` cpp
torch::Tensor forward(const torch::Tensor& input);
```

注意，`torch::Tensor` 本身是一个带引用计数的句柄；按值复制 Tensor
句柄通常不会复制底层 Tensor 数据。使用引用仍然可以避免不必要的句柄复制。

------------------------------------------------------------------------

## 1.3 对象生命周期（Object Lifetime）

对象生命周期是对象从开始存在到结束存在的时间区间。

``` cpp
#include <iostream>

class Object {
public:
    Object()  { std::cout << "Construct\n"; }
    ~Object() { std::cout << "Destruct\n"; }
};

int main() {
    std::cout << "Begin\n";
    {
        Object obj;
        std::cout << "Working\n";
    }
    std::cout << "End\n";
}
```

输出：

``` text
Begin
Construct
Working
Destruct
End
```

离开作用域时，局部对象自动析构。对于同一作用域中完成构造的局部对象，析构顺序与构造顺序相反。

### 生命周期与内存存在不是一回事

内存地址仍然可读，不代表原对象仍然处于生命周期内。对象生命周期结束后，继续通过旧指针访问对象可能导致未定义行为。

### 悬空指针（Dangling Pointer）

``` cpp
int* bad_function() {
    int a = 10;
    return &a;  // 错误：返回局部对象地址
}

int main() {
    int* p = bad_function();
    std::cout << *p;  // 未定义行为
}
```

`a` 的生命周期在函数返回时结束。`p`
虽然保存了一个地址，但它不再指向一个可合法访问的 `int` 对象。

### Use After Free

``` cpp
int* p = new int(10);
delete p;

std::cout << *p; // 错误：释放后使用
```

常见内存错误包括：

-   Dangling Pointer：悬空指针。
-   Use After Free：释放后使用。
-   Double Free：同一资源被释放两次。
-   Memory Leak：资源不再可达但没有释放。
-   Buffer Overflow：越界访问。

在 AI Infra 中，异步执行会让生命周期问题更复杂。例如 GPU Kernel
可能仍在使用某块设备内存，而 Host
侧已经错误地回收或复用了它。资源的释放时机必须与实际使用完成的时机匹配。

------------------------------------------------------------------------

# 2. 栈与堆

## 2.1 典型进程内存布局

一个典型 Linux 进程的虚拟地址空间可以粗略理解为：

-   Text：程序机器指令。
-   Data：已初始化的全局变量和静态变量。
-   BSS：零初始化或未显式初始化的全局变量和静态变量。
-   Heap：动态分配区域。
-   mmap 区域：共享库、文件映射及其他映射区域。
-   Stack：函数调用栈和常见的局部变量存储区域。

这只是典型布局示意，并不是 C++
标准规定的固定内存布局。实际地址空间受操作系统、链接器、ASLR
和运行时实现影响。

## 2.2 栈（Stack）

栈主要用于函数调用管理、局部变量等。函数调用通常建立新的栈帧，函数返回时相应栈帧退出。

``` cpp
void func() {
    int a = 10;
    float b = 3.14f;
    int arr[100];
}
```

这些普通局部变量通常具有自动存储期，常见实现会将它们放在栈上；但编译器也可能将变量优化到寄存器中，或消除变量。

栈通常具有以下特点：

-   函数调用和返回时自动管理。
-   分配与释放开销通常较低。
-   每个线程通常有自己的线程栈。
-   容量相对有限。
-   局部对象通常在离开作用域时析构。

查看 Linux 当前 shell 的栈大小限制：

``` bash
ulimit -s
```

例如输出 `8192` 通常表示 8192 KB。具体限制因环境而异。

大型局部数组可能导致栈溢出：

``` cpp
int main() {
    float arr[10000000]; // 约 40 MB
    arr[0] = 1.0f;
}
```

是否溢出取决于线程栈大小、编译器优化和运行环境。

## 2.3 堆（Heap）

堆用于动态内存分配：

``` cpp
int* p = new int(10);
delete p;
```

动态数组：

``` cpp
float* data = new float[1000000];
data[0] = 1.0f;
delete[] data;
```

这里通常是：

-   指针变量 `data` 本身是一个局部变量，常见情况下位于栈上。
-   `new[]` 分配的数组位于动态分配存储区域。
-   `delete[]` 负责结束相应对象生命周期并释放分配的存储。

如果忘记
`delete[]`，可能发生内存泄漏。若在多个分支中手动管理资源，异常或提前返回也容易导致遗漏。

## 2.4 栈与堆对比

  特性         栈                     堆
  ------------ ---------------------- ------------------------------------
  管理方式     通常自动管理           动态分配与释放
  分配与释放   通常开销较低           通常需要分配器管理
  容量         相对有限               通常较大
  生命周期     常与作用域相关         由资源管理逻辑决定
  碎片         通常较少               可能产生碎片
  线程关系     每个线程通常有独立栈   同一进程线程共享地址空间中的堆区域
  常见用途     函数调用、局部对象     动态数组、容器底层存储、Buffer

不要简单认为"栈上的访问一定比堆快"。栈的主要优势通常在分配与释放方式；数据访问性能还取决于
Cache、内存布局、访问模式、编译器优化等。

## 2.5 与 GPU 显存管理的联系

CUDA 代码中常见：

``` cpp
float* d_data = nullptr;

cudaMalloc(&d_data, 1024 * sizeof(float));
cudaFree(d_data);
```

`d_data` 是 Host 侧的指针变量，保存 Device 内存地址。普通 `cudaMalloc`
分配的 Device 内存不能直接通过 CPU 解引用访问。

频繁申请和释放设备内存可能带来开销，因此推理框架会使用 Memory Pool
或缓存分配器，复用已申请的内存块。

PyTorch CUDA Caching Allocator 和 vLLM 的 KV Cache Block
管理都涉及资源复用思想，但它们的具体数据结构和管理策略并不相同。

------------------------------------------------------------------------

# 3. RAII：资源获取即初始化

RAII 全称 Resource Acquisition Is Initialization，核心思想是：

> 将资源的生命周期绑定到对象的生命周期上：构造时获取资源，析构时释放资源。

RAII 不只用于内存，也适用于文件句柄、互斥锁、网络连接、CUDA Stream、CUDA
Event 和 GPU Buffer 等资源。

## 3.1 手动管理资源的问题

``` cpp
void process() {
    float* data = new float[1024];

    if (some_error()) {
        return; // 忘记 delete[]，发生泄漏
    }

    delete[] data;
}
```

如果函数提前返回或抛出异常，手动释放逻辑可能无法执行。

## 3.2 用 RAII 封装资源

``` cpp
#include <cstddef>
#include <iostream>

class Buffer {
private:
    float* data_;

public:
    explicit Buffer(std::size_t size)
        : data_(new float[size]) {
        std::cout << "Allocate\n";
    }

    ~Buffer() {
        delete[] data_;
        std::cout << "Free\n";
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    float* data() {
        return data_;
    }
};

void process() {
    Buffer buffer(1024);
    buffer.data()[0] = 1.0f;
    return; // 自动调用析构函数
}
```

当 `buffer`
离开作用域时，析构函数自动执行。正常的异常栈展开过程中，已经完成构造的局部对象也会析构。

注意：上面示例为了突出
RAII，禁用了拷贝，但没有实现移动操作。若需要让这个类支持移动，应正确实现移动构造和移动赋值，或者直接使用标准库容器管理资源。

## 3.3 RAII 与互斥锁

``` cpp
#include <mutex>

std::mutex mtx;

void process() {
    std::lock_guard<std::mutex> lock(mtx);

    // 临界区
} // lock 析构，自动解锁
```

`lock_guard`
构造时加锁，析构时解锁。即使中间发生异常，也能在正常栈展开过程中释放锁。

## 3.4 简化版 CUDA RAII Buffer

``` cpp
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstddef>

class GPUBuffer {
private:
    float* ptr_ = nullptr;

public:
    explicit GPUBuffer(std::size_t n) {
        cudaError_t err = cudaMalloc(
            reinterpret_cast<void**>(&ptr_),
            n * sizeof(float)
        );

        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
    }

    ~GPUBuffer() {
        if (ptr_) {
            cudaFree(ptr_);
        }
    }

    GPUBuffer(const GPUBuffer&) = delete;
    GPUBuffer& operator=(const GPUBuffer&) = delete;

    float* data() const {
        return ptr_;
    }
};
```

使用：

``` cpp
int main() {
    GPUBuffer buffer(1024);

    cudaMemset(buffer.data(), 0, 1024 * sizeof(float));
    cudaDeviceSynchronize();
}
```

这是教学用的简化封装。生产级代码还需要考虑：

-   `cudaFree` 等 API 的错误处理。
-   多 GPU 设备上下文。
-   CUDA Stream 上的异步操作。
-   内存是否仍被 GPU 工作使用。
-   移动语义和所有权转移。
-   更合适的异步回收或内存池机制。

------------------------------------------------------------------------

# 4. 移动语义

移动语义是 C++11 引入的特性，主要用于避免不必要的资源拷贝。

## 4.1 左值、右值与右值引用

``` cpp
int a = 10;
int b = a + 1;
```

粗略理解：

-   `a`、`b` 作为表达式是左值（lvalue）。
-   `10`、`a + 1` 是纯右值（prvalue）。
-   `std::move(a)` 通常会将表达式转换为将亡值（xvalue）。

``` cpp
int a = 10;

int& ref1 = a;    // 左值引用
int&& ref2 = 20;  // 右值引用
```

重要规则：有名字的右值引用变量，在表达式中本身是左值。

## 4.2 拷贝为什么可能很贵？

``` cpp
std::vector<float> a(100000000);
std::vector<float> b = a;
```

1 亿个 `float`，若每个占 4 字节，数据约为 400 MB。拷贝后 `a` 和 `b`
各自拥有一份独立数据，复制工作量是 O(N)。

## 4.3 std::move

``` cpp
std::vector<float> a(100000000);
std::vector<float> b = std::move(a);
```

对于默认分配器的
`std::vector`，移动构造通常只需转移底层存储的所有权，而不必逐个复制元素。

关键点：

> `std::move`
> 本身不移动数据。它只是一个类型转换工具，使表达式可以匹配移动构造函数或移动赋值运算符。真正的资源转移发生在移动操作中。

## 4.4 自己实现移动构造与移动赋值

``` cpp
#include <cstddef>
#include <utility>

class Buffer {
private:
    float* data_;
    std::size_t size_;

public:
    explicit Buffer(std::size_t n)
        : data_(new float[n]), size_(n) {}

    ~Buffer() {
        delete[] data_;
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            delete[] data_;

            data_ = other.data_;
            size_ = other.size_;

            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    float* data() {
        return data_;
    }
};
```

移动构造完成三件事：

1.  接管原对象的指针。
2.  接管资源大小等状态。
3.  将原对象置于可安全析构的状态，避免两个对象重复释放同一资源。

### 移动后的对象还能使用吗？

标准库类型的移动后对象通常处于"有效但未指定状态"（valid but unspecified
state）。可以销毁它、重新赋值，也可以执行满足其前置条件的操作，但不能假设它仍保留原数据。

### 为什么移动操作常标记 noexcept？

容器扩容时，如果移动可能抛出异常，并且元素支持拷贝，`std::vector`
等容器可能选择拷贝，以满足异常安全保证。若移动操作能够保证不抛异常，标记
`noexcept` 有助于容器选择移动。

## 4.5 Rule of Five 与 Rule of Zero

直接管理资源的类，需要考虑五个特殊成员函数：

1.  析构函数。
2.  拷贝构造函数。
3.  拷贝赋值运算符。
4.  移动构造函数。
5.  移动赋值运算符。

这称为 Rule of Five。

现代 C++ 更推荐 Rule of Zero：尽量用
`std::vector`、`std::string`、智能指针等管理资源，让这些成员自动处理生命周期。

``` cpp
#include <vector>

class Buffer {
private:
    std::vector<float> data_;

public:
    explicit Buffer(std::size_t n) : data_(n) {}
};
```

这种设计通常更安全，也更容易维护。

------------------------------------------------------------------------

# 5. 智能指针：unique_ptr、shared_ptr、weak_ptr

智能指针是 RAII 思想在指针资源管理上的具体应用。

需要：

``` cpp
#include <memory>
```

## 5.1 unique_ptr：独占所有权

``` cpp
auto p = std::make_unique<int>(10);
std::cout << *p << '\n';
```

`unique_ptr` 表达独占所有权。对象离开作用域时，所管理的资源自动释放。

不能拷贝：

``` cpp
auto p1 = std::make_unique<int>(10);
auto p2 = p1; // 编译错误
```

可以移动：

``` cpp
auto p2 = std::move(p1);
```

移动后 `p2` 拥有对象，`p1` 变为空指针。

常用接口：

``` cpp
auto p = std::make_unique<int>(10);

int* raw = p.get(); // 获取裸指针，不转移所有权
p.reset();          // 释放当前对象
```

`release()` 的行为不同：

``` cpp
auto p = std::make_unique<int>(10);
int* raw = p.release(); // 放弃所有权，但不释放对象

delete raw; // 调用方负责释放
```

数组形式：

``` cpp
auto data = std::make_unique<float[]>(1024);
data[0] = 1.0f;
```

### AI Infra 中的应用

``` cpp
class InferenceEngine {
private:
    std::unique_ptr<Model> model_;
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<MemoryPool> memory_pool_;
};
```

如果 Engine 独占这些组件，`unique_ptr` 能明确表达所有权，并在 Engine
析构时自动释放组件。

一般原则：不需要共享所有权时，优先考虑 `unique_ptr`。

## 5.2 shared_ptr：共享所有权

``` cpp
auto p1 = std::make_shared<int>(10);
auto p2 = p1;
auto p3 = p1;

std::cout << p1.use_count(); // 3
```

多个 `shared_ptr`
可以共享同一个对象。最后一个强所有者销毁或放弃所有权时，对象被销毁。

典型实现中，`shared_ptr` 关联一个控制块，控制块通常保存：

-   强引用计数。
-   弱引用相关计数。
-   删除器。
-   可能还有分配器信息。

常见 64 位实现中：

``` cpp
sizeof(std::unique_ptr<int>); // 通常 8
sizeof(std::shared_ptr<int>); // 通常 16
```

具体大小由实现决定，不是标准保证。

### shared_ptr 的开销与线程安全

`shared_ptr`
拷贝需要更新引用计数。常见实现使用原子操作管理控制块计数，因此会有额外开销。

需要区分：

-   不同 `shared_ptr`
    实例共享同一个控制块时，所有权计数的管理具备相应线程安全保证。
-   这不代表被管理对象本身是线程安全的。
-   对同一个 `shared_ptr` 变量进行并发读写，也需要适当同步。

高频推理调度路径中，不必要的 `shared_ptr` 拷贝可能带来额外开销。

## 5.3 weak_ptr：非拥有观察者

`shared_ptr` 之间可能形成循环引用：

``` cpp
struct B;

struct A {
    std::shared_ptr<B> b;
};

struct B {
    std::shared_ptr<A> a;
};

int main() {
    auto a = std::make_shared<A>();
    auto b = std::make_shared<B>();

    a->b = b;
    b->a = a;
}
```

A 和 B
互相持有。外部变量销毁后，彼此的强引用计数仍不为零，可能造成资源泄漏。

将其中一个非拥有方向改成 `weak_ptr`：

``` cpp
struct B;

struct A {
    std::shared_ptr<B> b;
};

struct B {
    std::weak_ptr<A> a;
};
```

`weak_ptr` 不增加强引用计数，也不会阻止对象销毁。

使用时通过 `lock()` 获取临时的 `shared_ptr`：

``` cpp
if (auto ptr = weak.lock()) {
    // 对象仍然存在，可以在 ptr 生命周期内安全持有它
}
```

## 5.4 指针类型如何选择？

  类型              所有权语义             常见用途
  ----------------- ---------------------- --------------------------------
  `T*`              类型本身不表达所有权   非拥有访问、底层内存操作
  `T&`              非拥有引用             必须存在的对象参数
  `unique_ptr<T>`   独占所有权             独占组件、Buffer
  `shared_ptr<T>`   共享所有权             多模块共同持有对象
  `weak_ptr<T>`     非拥有观察             缓存、观察者关系、打破循环引用

设计接口时，先问三个问题：

1.  谁拥有资源？
2.  谁负责释放？
3.  资源需要存活多久？

这三个问题比单纯选择指针语法更重要。

------------------------------------------------------------------------

# 6. 内存对齐

## 6.1 什么是内存对齐？

内存对齐是指对象的起始地址需要满足一定的地址边界要求。

在常见 x86-64 平台上，可能看到以下典型值：

  类型         `sizeof`   `alignof`（常见值）
  ---------- ---------- ---------------------
  `char`              1                     1
  `short`             2                     2
  `int`               4                     4
  `float`             4                     4
  `double`            8                     8
  `void*`             8                     8

例如 `int` 的对齐要求为 4 时，合法对象地址通常满足：

\[ `\text{address}`{=tex}`\bmod 4`{=tex}=0 \]

对齐要求受平台和 ABI 影响，不能把上表当作所有平台的绝对规则。

## 6.2 结构体 Padding

``` cpp
struct A {
    char a;
    double b;
    int c;
};
```

成员大小之和是 1 + 8 + 4 = 13 字节，但在常见 x86-64 ABI 下：

``` cpp
sizeof(A); // 通常为 24
```

原因是编译器会插入 Padding：

  成员               起始偏移   大小
  ---------------- ---------- ------
  `a`                       0      1
  成员间 Padding            1      7
  `b`                       8      8
  `c`                      16      4
  尾部 Padding             20      4
  合计                            24

尾部 Padding 使结构体数组中的每个元素都能满足结构体自身的对齐要求。

## 6.3 调整成员顺序减少 Padding

``` cpp
struct B {
    double b;
    int c;
    char a;
};
```

在常见 x86-64 ABI 下，`sizeof(B)` 通常为 16 字节。

  成员             起始偏移   大小
  -------------- ---------- ------
  `b`                     0      8
  `c`                     8      4
  `a`                    12      1
  尾部 Padding           13      3
  合计                          16

如果有数百万个结构体对象，单个对象节省几个字节也可能形成可观的总内存节省。

但调整成员顺序需要考虑 ABI
兼容性、序列化格式和实际访问模式，不能只追求结构体最小尺寸。

## 6.4 alignof、alignas 与 offsetof

``` cpp
#include <iostream>
#include <cstddef>

struct alignas(64) Data {
    int value;
};

int main() {
    std::cout << sizeof(Data) << '\n';
    std::cout << alignof(Data) << '\n';
}
```

在支持 64 字节扩展对齐的常见平台上，`alignof(Data)` 为
64，`sizeof(Data)` 通常也会是 64 的倍数。

`offsetof` 可以查看标准布局类型成员的偏移：

``` cpp
#include <cstddef>

struct A {
    char a;
    double b;
    int c;
};

std::cout << offsetof(A, b) << '\n';
```

### CUDA 中的对齐

CUDA 中常见向量类型：

``` cpp
float4 value;
```

`float4` 通常占 16 字节，并要求 16
字节对齐。满足对齐等条件时，向量化访存可能减少部分内存指令开销。

------------------------------------------------------------------------

# 7. 缓存局部性

## 7.1 为什么需要 Cache？

CPU 计算速度远高于访问主存的速度。现代 CPU
使用多级缓存减少平均访存延迟。

常见层级：

-   Registers：寄存器。
-   L1 Cache：一级缓存。
-   L2 Cache：二级缓存。
-   L3 Cache：末级缓存，通常由多个核心共享或部分共享。
-   DRAM：主存。

延迟和容量取决于 CPU
架构、缓存配置、访问模式和系统状态。不要把某一组纳秒数字当成固定规律。

## 7.2 Cache Line

CPU 缓存通常以 Cache Line 为单位传输数据。现代 x86 CPU 常见 Cache Line
大小是 64 字节。

若 `float` 为 4 字节，一条 64 字节缓存行可以容纳 16 个 `float`。

因此访问一个数组元素时，相邻元素也可能一起进入缓存。这就是空间局部性的硬件基础之一。

## 7.3 时间局部性（Temporal Locality）

如果某个数据刚刚被访问，那么它在不久后可能再次被访问。

``` cpp
int sum = 0;
for (int i = 0; i < 1000; ++i) {
    sum += a[0];
}
```

这里反复访问同一个元素，具有时间局部性。编译器也可能进一步把值保存在寄存器中，甚至优化掉整个循环。

矩阵乘法中的 Tiling（分块）会把一小块数据加载到 Cache 或 GPU Shared
Memory 中，重复利用，减少对更慢存储层级的访问。

## 7.4 空间局部性（Spatial Locality）

如果访问了某个地址，那么附近地址的数据也可能很快被访问。

连续遍历数组：

``` cpp
for (int i = 0; i < N; ++i) {
    sum += arr[i];
}
```

通常具有良好的空间局部性。

跨步访问：

``` cpp
for (int i = 0; i < N; i += 16) {
    sum += arr[i];
}
```

如果每个 `float` 为 4 字节，步长 16 对应 64
字节，可能使每次访问都落到新的缓存行，降低一条缓存行中数据的利用率。

## 7.5 行优先与列优先访问

C++ 原生二维数组采用行优先（Row-major）布局：

``` cpp
float matrix[4][4];
```

内存排列大致是：

``` text
matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
matrix[1][0], matrix[1][1], matrix[1][2], matrix[1][3],
...
```

按行访问：

``` cpp
for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
        sum += matrix[i][j];
    }
}
```

按列访问：

``` cpp
for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
        sum += matrix[i][j];
    }
}
```

按行访问通常具有更好的空间局部性。对足够大的矩阵，按行遍历往往明显快于按列遍历。

## 7.6 AoS 与 SoA

AoS（Array of Structures）：

``` cpp
struct Token {
    int id;
    float score;
    float probability;
};

Token tokens[1024];
```

内存布局是一个 Token 的各个字段连续，然后是下一个 Token。

SoA（Structure of Arrays）：

``` cpp
struct Tokens {
    int ids[1024];
    float scores[1024];
    float probabilities[1024];
};
```

同一字段的数据连续存储。

如果某个计算只需要所有 Token 的 `score`，SoA 可能更有利于连续访问和 SIMD
向量化；如果每次都需要一个 Token 的所有字段，AoS 也可能更合适。

没有绝对最优的数据布局，需要根据访问模式和计算方式选择。

## 7.7 False Sharing（伪共享）

假设两个线程修改不同变量：

``` cpp
#include <atomic>

struct Counters {
    std::atomic<int> a{0};
    std::atomic<int> b{0};
};
```

线程 A 只修改 `a`，线程 B 只修改
`b`。逻辑上两个变量独立，但如果它们处于同一个 Cache
Line，缓存一致性协议可能导致缓存行在核心之间频繁转移，降低性能。

可以通过填充和对齐缓解：

``` cpp
struct Counters {
    alignas(64) std::atomic<int> a{0};
    alignas(64) std::atomic<int> b{0};
};
```

这里假设目标 CPU 的 Cache Line 为 64 字节。C++17 还可以了解
`std::hardware_destructive_interference_size`。

False Sharing
在多线程推理调度器、线程池、并发队列和性能计数器中值得关注。

------------------------------------------------------------------------

# 8. 与 AI Infra 的联系

  C++ 知识        AI Infra 对应场景
  --------------- ----------------------------------
  指针运算        CUDA Kernel、Tensor 地址计算
  引用            C++ API、避免不必要的对象拷贝
  对象生命周期    Tensor 生命周期、异步资源管理
  栈与堆          Host 内存管理、动态 Buffer
  RAII            CUDA Stream、Event、显存资源封装
  移动语义        Buffer 所有权转移
  `unique_ptr`    推理引擎组件管理
  `shared_ptr`    多模块共享对象生命周期
  内存对齐        SIMD、CUDA 向量化访存
  缓存局部性      GEMM、Tiling、FlashAttention
  False Sharing   多线程调度器优化

## 8.1 CPU 与 GPU 的存储层次

CPU 侧常见层级：

-   Registers。
-   L1 Cache。
-   L2 Cache。
-   L3 Cache。
-   DRAM。

GPU 侧常见层级：

-   Registers：线程私有寄存器。
-   Shared Memory：线程块内共享、软件显式管理。
-   L1 Cache：SM 局部缓存，具体组织依架构而异。
-   L2 Cache：设备级缓存。
-   Global Memory：全局显存。

GPU Shared Memory 是软件显式管理的存储空间，不等同于 CPU L1
Cache，也不是严格串联的缓存层级。

后续学习 CUDA 性能优化时，需要重点理解：

-   Coalesced Access：合并访存。
-   Shared Memory Tiling：共享内存分块。
-   Bank Conflict：存储体冲突。
-   Occupancy：占用率。
-   Register Pressure：寄存器压力。
-   Memory Bandwidth：内存带宽。

------------------------------------------------------------------------

# 9. 代码实验

建议在 Linux 服务器上使用 C++17。前几个实验只需要 CPU，不需要占用 GPU。

## 实验 1：观察对象生命周期（约 20 分钟）

创建文件 `lifetime.cpp`：

``` cpp
#include <iostream>

class Object {
public:
    Object() {
        std::cout << "Constructor: " << this << "\n";
    }

    ~Object() {
        std::cout << "Destructor: " << this << "\n";
    }
};

int main() {
    Object a;

    {
        Object b;
        Object c;
    }

    Object* d = new Object;
    delete d;
}
```

编译运行：

``` bash
g++ -std=c++17 -O0 -g lifetime.cpp -o lifetime
./lifetime
```

观察：

-   局部对象的构造顺序。
-   局部对象的析构顺序。
-   堆对象的析构时机。
-   不同对象的地址。

## 实验 2：使用 AddressSanitizer 检测内存错误（约 30 分钟）

创建 `memory_bug.cpp`：

``` cpp
#include <iostream>

int main() {
    int* p = new int[10];

    p[0] = 100;

    delete[] p;

    std::cout << p[0] << std::endl;
}
```

编译运行：

``` bash
g++ -std=c++17 -g -O0 \
    -fsanitize=address \
    -fno-omit-frame-pointer \
    memory_bug.cpp -o memory_bug

./memory_bug
```

预期会看到类似：

``` text
ERROR: AddressSanitizer: heap-use-after-free
```

进一步尝试构造：

-   数组越界。
-   Double Free。
-   Memory Leak。
-   返回局部变量地址。

AddressSanitizer 是 C++ Infra 开发中非常实用的调试工具。

## 实验 3：比较拷贝与移动性能（约 30 分钟）

创建 `move_benchmark.cpp`：

``` cpp
#include <iostream>
#include <vector>
#include <chrono>
#include <utility>

using Clock = std::chrono::steady_clock;

int main() {
    constexpr std::size_t N = 20000000;

    std::vector<float> a(N, 1.0f);

    auto start = Clock::now();
    std::vector<float> b = a;
    auto end = Clock::now();

    std::cout << "Copy: "
              << std::chrono::duration<double, std::milli>(
                     end - start
                 ).count()
              << " ms\n";

    std::cout << "Before move: "
              << static_cast<const void*>(a.data())
              << "\n";

    start = Clock::now();
    std::vector<float> c = std::move(a);
    end = Clock::now();

    std::cout << "Move: "
              << std::chrono::duration<double, std::milli>(
                     end - start
                 ).count()
              << " ms\n";

    std::cout << "After move: "
              << static_cast<const void*>(c.data())
              << "\n";

    std::cout << b[N - 1] + c[N - 1] << "\n";
}
```

编译运行：

``` bash
g++ -std=c++17 -O2 move_benchmark.cpp -o move_benchmark
./move_benchmark
```

预期现象：

-   拷贝耗时明显大于移动耗时。
-   对默认分配器的 `std::vector`，移动前 `a.data()` 与移动后 `c.data()`
    通常相同。
-   移动后不要假设 `a` 仍然保存原数据。

具体耗时以服务器实际结果为准。

## 实验 4：验证内存对齐（约 20 分钟）

创建 `alignment.cpp`：

``` cpp
#include <iostream>
#include <cstddef>

struct A {
    char a;
    double b;
    int c;
};

struct B {
    double b;
    int c;
    char a;
};

int main() {
    std::cout << "sizeof(A): " << sizeof(A) << "\n";
    std::cout << "sizeof(B): " << sizeof(B) << "\n";

    std::cout << "alignof(A): " << alignof(A) << "\n";

    std::cout << "offset a: " << offsetof(A, a) << "\n";
    std::cout << "offset b: " << offsetof(A, b) << "\n";
    std::cout << "offset c: " << offsetof(A, c) << "\n";
}
```

编译运行：

``` bash
g++ -std=c++17 -O2 alignment.cpp -o alignment
./alignment
```

常见 x86-64 Linux 平台预期结果：

``` text
sizeof(A): 24
sizeof(B): 16
alignof(A): 8
offset a: 0
offset b: 8
offset c: 16
```

注意：具体结果取决于 ABI 和平台。

## 实验 5：验证缓存局部性（约 45 分钟）

创建 `cache_benchmark.cpp`：

``` cpp
#include <iostream>
#include <vector>
#include <chrono>
#include <string>

using Clock = std::chrono::steady_clock;

constexpr int N = 4096;

double row_sum(const std::vector<float>& data) {
    double sum = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            sum += data[i * N + j];
        }
    }

    return sum;
}

double col_sum(const std::vector<float>& data) {
    double sum = 0;

    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            sum += data[i * N + j];
        }
    }

    return sum;
}

int main(int argc, char** argv) {
    std::vector<float> data(N * N, 1.0f);

    std::string mode = argc > 1 ? argv[1] : "row";
    double result = 0;

    auto start = Clock::now();

    for (int k = 0; k < 5; ++k) {
        result += mode == "row"
            ? row_sum(data)
            : col_sum(data);
    }

    auto end = Clock::now();

    std::cout << mode << ": "
              << std::chrono::duration<double, std::milli>(
                     end - start
                 ).count()
              << " ms\n";

    std::cout << "sum: " << result << "\n";
}
```

编译运行：

``` bash
g++ -std=c++17 -O3 -march=native \
    cache_benchmark.cpp -o cache_benchmark

./cache_benchmark row
./cache_benchmark col
```

可进一步使用 Linux `perf`：

``` bash
perf stat -e cycles,instructions,cache-references,cache-misses \
    ./cache_benchmark row

perf stat -e cycles,instructions,cache-references,cache-misses \
    ./cache_benchmark col
```

重点观察：

  指标                 含义
  -------------------- --------------------------
  `cycles`             CPU 时钟周期
  `instructions`       执行指令数
  `cache-references`   硬件统计的缓存访问事件
  `cache-misses`       硬件统计的缓存未命中事件
  IPC                  每周期执行的指令数
  elapsed time         程序实际耗时

注意：具体硬件事件定义取决于 CPU 的 PMU 实现。服务器可能限制 `perf`
权限；遇到权限问题时先用程序计时，不要擅自修改共享服务器安全配置。

## 实验 6：用 PyTorch 理解 Tensor Stride（约 20 分钟）

``` python
import torch

a = torch.arange(12).reshape(3, 4)
b = a.T
c = b.contiguous()

for name, t in [('a', a), ('b', b), ('c', c)]:
    print(name)
    print(t)
    print("shape:", t.shape)
    print("stride:", t.stride())
    print("data_ptr:", hex(t.data_ptr()))
    print("contiguous:", t.is_contiguous())
    print()
```

重点理解：

  Tensor   Shape      Stride     是否连续
  -------- ---------- ---------- ----------
  `a`      `(3, 4)`   `(4, 1)`   是
  `b`      `(4, 3)`   `(1, 4)`   否
  `c`      `(4, 3)`   `(3, 1)`   是

`a` 和 `b` 通常共享底层 Storage，转置通常只改变 Tensor
的元数据。`b.contiguous()` 在这里会重新生成连续布局并复制数据。

对普通二维 Strided Tensor，元素地址可表示为：

\[ `\operatorname{addr}`{=tex}(i,j)=`\operatorname{data\_ptr}`{=tex} +(i
s_0+j s_1)`\times`{=tex}`\operatorname{element\_size}`{=tex} \]

其中 (s_0,s_1) 是两个维度的 Stride。

------------------------------------------------------------------------

# 10. 面试自测题

建议先自己口述，再查看参考答案。

### 1. 指针和引用有什么区别？

指针可以为空、可以重新指向其他对象，并支持受规则限制的指针运算；引用必须绑定有效对象或函数，初始化后不能重新绑定。

### 2. 栈一定比堆快吗？

不一定。栈的分配和释放通常开销更低，但实际访存性能取决于
Cache、数据布局、访问模式和编译器优化。

### 3. 什么是 RAII？

将资源生命周期绑定到对象生命周期：构造时获取资源，析构时释放资源，以此实现自动资源管理和异常安全。

### 4. `std::move` 真的会移动数据吗？

不会。它本身只进行类型转换，使表达式能够匹配移动操作。真正的资源转移由移动构造或移动赋值完成。

### 5. 移动构造为什么要处理原对象？

对于直接拥有裸指针的资源类，需要把原对象置于可安全析构的状态，避免两个对象重复释放同一资源。

### 6. `unique_ptr` 为什么不能拷贝？

它表达独占所有权。拷贝会破坏独占语义，但可以通过移动转移所有权。

### 7. `shared_ptr` 是线程安全的吗？

共享控制块的引用计数管理有相应线程安全保证，但被管理对象本身不因此自动线程安全；对同一个
`shared_ptr` 变量的并发修改也需要适当同步。

### 8. 如何解决 `shared_ptr` 循环引用？

把循环关系中不需要拥有资源的一侧改为 `weak_ptr`。

### 9. 结构体为什么需要 Padding？

为了满足成员对齐要求，并保证结构体数组中每个元素都满足结构体本身的对齐要求。

### 10. 为什么二维数组按行遍历通常更快？

C++
原生二维数组采用行优先布局，按行遍历具有较好的空间局部性，通常能更充分利用缓存行。

### 11. 什么是 False Sharing？

多个线程修改同一缓存行中的不同变量，可能导致缓存一致性协议频繁转移缓存行，产生额外开销。

### 12. PyTorch 的 `transpose` 为什么通常不需要复制数据？

它通常只修改 Tensor 的 Shape、Stride 等元数据，底层 Storage
仍然共享。需要连续布局时，可以调用 `contiguous()`。

------------------------------------------------------------------------

# 11. 推荐资料

  ------------------------------------------------------------------------------------------------------------------------------------
  资料                                                                                    建议重点
  --------------------------------------------------------------------------------------- --------------------------------------------
  [cppreference](https://en.cppreference.com/)                                            对象生命周期、移动构造、智能指针、内存模型

  《Effective Modern C++》                                                                智能指针、移动语义、现代 C++ 接口设计

  《深入理解计算机系统》（CSAPP）                                                         第 6 章存储器层次结构、第 9 章虚拟内存

  [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)     Resource Management 部分

  [PyTorch Caching Allocator                                                              了解 GPU 内存缓存分配器
  源码](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp)   

  [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)   后续学习 GPU 内存层次与访存优化
  ------------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

# 学习完成标准

完成本章后，至少应当能够：

-   [ ] 解释指针、引用、解引用、指针算术和 `const` 指针。
-   [ ] 识别悬空指针、Use After Free、Double Free 和 Memory Leak。
-   [ ] 解释栈、堆和对象生命周期之间的关系。
-   [ ] 使用 RAII 封装一个拥有资源的类。
-   [ ] 解释左值、右值、右值引用和 `std::move`。
-   [ ] 写出基本的移动构造函数和移动赋值运算符。
-   [ ] 说明 `unique_ptr`、`shared_ptr`、`weak_ptr` 的所有权区别。
-   [ ] 解释结构体 Padding，并能使用 `sizeof`、`alignof`、`offsetof`
    验证。
-   [ ] 解释时间局部性、空间局部性、Cache Line 和 False Sharing。
-   [ ] 通过 PyTorch 的 `stride()`、`is_contiguous()` 和 `data_ptr()`
    理解 Tensor 内存布局。
-   [ ] 使用 AddressSanitizer 和基础 `perf` 命令分析程序。

## 建议学习节奏（约 5 小时）

  时间      内容
  --------- ----------------------------------
  40 分钟   指针、引用、对象生命周期、栈与堆
  40 分钟   RAII、移动语义、智能指针
  40 分钟   内存对齐、缓存局部性
  30 分钟   生命周期与 AddressSanitizer 实验
  30 分钟   拷贝与移动性能实验
  20 分钟   内存对齐实验
  45 分钟   Cache Benchmark 与 perf
  20 分钟   PyTorch Stride 实验
  15 分钟   面试题复盘

**本章最重要的两种思维：**

1.  **资源管理思维：**
    一块内存在哪里分配、谁拥有它、谁可以访问它、什么时候释放它？
2.  **性能优化思维：**
    数据如何排列、如何访问、是否发生不必要的拷贝、是否充分利用缓存、是否存在不必要的内存传输？

后续学习 CUDA Kernel、Memory Pool、PagedAttention、FlashAttention 和
vLLM 推理调度时，这些基础知识都会反复出现。
