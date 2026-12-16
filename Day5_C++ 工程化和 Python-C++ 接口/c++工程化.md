# Day 5：C++ 工程化和 Python/C++ 接口

> 学习目标：把独立的 C++ 代码组织成可构建、可测试、可被 Python
> 调用的工程，为后续学习 PyTorch C++ Extension、CUDA 自定义算子和 vLLM
> 源码打基础。
>
> 建议学习时长：4～6 小时。今天的基础实验只需要 CPU，不需要额外配置
> GPU。

## 一、整体知识地图

AI Infra 框架通常采用 Python 上层接口与 C++/CUDA 底层实现相结合的方式：

``` text
Python 应用层
  模型加载、推理请求、业务逻辑
          |
          v
Python / C++ Binding
  pybind11、PyTorch Dispatcher
          |
          v
C++ / CUDA 底层实现
  内存管理、算子、并行计算
          |
          v
CPU / GPU 硬件

CMake 构建、编译链接、单元测试贯穿整个工程
```

  学习内容          解决的问题
  ----------------- -----------------------------------------
  编译与链接        C++ 源代码如何变成可执行文件或库？
  静态库与动态库    如何复用、分发底层代码？
  CMake             如何管理多文件、多依赖的大型 C++ 项目？
  Python/C++ 接口   Python 如何调用 C++ 实现？
  pybind11          如何把 C++ 函数和类暴露给 Python？
  单元测试          如何自动验证底层实现的正确性？

建议顺序：编译链接 → CMake → ctypes → pybind11 → 单元测试 → 综合工程 →
vLLM 源码阅读。

------------------------------------------------------------------------

# 二、编译、链接、静态库、动态库

## 2.1 C++ 程序如何运行起来？

将下面的代码保存为 `main.cpp`：

``` cpp
#include <iostream>

int main() {
    std::cout << "Hello AI Infra" << std::endl;
    return 0;
}
```

执行：

``` bash
g++ main.cpp -o main
./main
```

这条命令背后通常包含四个阶段：

``` text
main.cpp
   |
   | 预处理：展开头文件、宏、条件编译
   v
main.i
   |
   | 编译：语法/类型检查、优化，生成汇编
   v
main.s
   |
   | 汇编：生成机器指令和目标文件
   v
main.o
   |
   | 链接：解析外部符号，合并目标文件和库
   v
main（可执行文件）
```

### ① 预处理（Preprocessing）

预处理器处理以 `#` 开头的指令：

-   `#include`：展开头文件。
-   `#define`：宏替换。
-   `#ifdef` / `#ifndef`：条件编译。
-   删除注释。

示例：

``` cpp
#define BLOCK_SIZE 256
int size = BLOCK_SIZE;
```

预处理后相当于：

``` cpp
int size = 256;
```

查看预处理结果：

``` bash
g++ -E main.cpp -o main.i
```

### ② 编译（Compilation）

编译器将预处理后的 C++
代码转换为汇编代码，并进行语法检查、类型检查和优化。

``` bash
g++ -S main.i -o main.s
```

例如：

``` cpp
int add(int a, int b) {
    return a + b;
}
```

在 x86-64 平台上，优化后可能出现类似的汇编指令：

``` asm
lea eax, [rdi + rsi]
ret
```

常见编译选项：

  参数           含义
  -------------- ----------------------------
  `-O0`          不进行大多数优化，方便调试
  `-O1`          基础优化
  `-O2`          常用综合优化
  `-O3`          更积极的性能优化
  `-g`           生成调试信息
  `-Wall`        开启一组常用编译警告
  `-std=c++17`   使用 C++17 标准

做性能实验时必须留意优化等级。Debug 与 Release 的性能可能差异很大。

### ③ 汇编（Assembly）

将汇编代码转换成机器指令，生成目标文件：

``` bash
g++ -c main.s -o main.o
```

目标文件通常还不能直接运行，因为其中可能存在尚未解析的外部符号。

常用查看工具：

``` bash
file main.o
nm -C main.o
objdump -d main.o
```

-   `file`：查看文件类型。
-   `nm -C`：查看符号，并尝试还原 C++ 修饰后的名称。
-   `objdump -d`：反汇编机器指令。

### ④ 链接（Linking）

链接器把多个目标文件和库连接起来，解析符号引用，生成可执行文件或共享库：

``` bash
g++ main.o -o main
```

## 2.2 多文件编译与链接

项目结构：

``` text
project/
├── main.cpp
├── math_ops.h
└── math_ops.cpp
```

`math_ops.h`：

``` cpp
#pragma once

int add(int a, int b);
int multiply(int a, int b);
```

`math_ops.cpp`：

``` cpp
#include "math_ops.h"

int add(int a, int b) {
    return a + b;
}

int multiply(int a, int b) {
    return a * b;
}
```

`main.cpp`：

``` cpp
#include <iostream>
#include "math_ops.h"

int main() {
    std::cout << add(3, 4) << std::endl;
    std::cout << multiply(3, 4) << std::endl;
    return 0;
}
```

分别编译，再链接：

``` bash
g++ -c main.cpp -o main.o
g++ -c math_ops.cpp -o math_ops.o
g++ main.o math_ops.o -o main
./main
```

如果只编译 `main.cpp`：

``` bash
g++ main.cpp -o main
```

可能出现：

``` text
undefined reference to `add(int, int)'
undefined reference to `multiply(int, int)'
collect2: error: ld returned 1 exit status
```

原因是编译器看到了函数声明，但链接器没有找到函数实现。

常见错误阶段：

  错误                               发生阶段          常见原因
  ---------------------------------- ----------------- ------------------
  `was not declared in this scope`   编译              未声明变量或函数
  `No such file or directory`        预处理/文件查找   找不到头文件
  `undefined reference`              链接              缺少函数实现或库
  `multiple definition`              链接              符号被重复定义
  `Segmentation fault`               运行              非法内存访问

## 2.3 静态库（Static Library）

Linux 静态库通常以 `.a` 结尾，例如 `libmath_ops.a`。

``` bash
# 编译目标文件
g++ -c math_ops.cpp -o math_ops.o

# 将目标文件打包成静态库
ar rcs libmath_ops.a math_ops.o

# 链接静态库
g++ main.cpp ./libmath_ops.a -o main
```

静态链接时，链接器通常会把静态库中被需要的目标代码合入最终产物。

优点：

-   部署相对简单，不需要单独携带该静态库。
-   对库文件的运行时依赖较少。

缺点：

-   可执行文件可能变大。
-   库更新后，通常需要重新链接应用程序。

注意：可执行文件仍可能动态依赖 C++ 标准库、系统库等其他组件。

## 2.4 动态库（Shared Library）

Linux 动态库通常以 `.so` 结尾。

``` bash
g++ -fPIC -shared math_ops.cpp -o libmath_ops.so
```

-   `-fPIC`：生成位置无关代码（Position Independent Code）。
-   `-shared`：生成共享库。

链接动态库：

``` bash
g++ main.cpp -L. -lmath_ops -o main
```

-   `-L.`：把当前目录加入链接阶段的库搜索路径。
-   `-lmath_ops`：查找 `libmath_ops.so` 或 `libmath_ops.a`。

运行时让动态链接器找到当前目录下的库：

``` bash
LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH}" ./main
```

也可以在链接时设置相对可执行文件的运行时搜索路径：

``` bash
g++ main.cpp -L. -lmath_ops \
    -Wl,-rpath,'$ORIGIN' -o main
./main
```

多个进程可以共享动态库的只读代码页，但各自的全局变量和运行状态并不会因此自动共享。

## 2.5 静态库与动态库对比

  对比项                   静态库                     动态库
  ------------------------ -------------------------- -----------------------
  Linux 后缀               `.a`                       `.so`
  Windows 常见后缀         `.lib`                     `.dll`
  使用方式                 所需代码通常在链接时合入   运行时加载/解析共享库
  可执行文件大小           通常较大                   通常较小
  运行时是否需要该库文件   不需要该静态库本身         需要动态库
  库更新                   通常重新链接               ABI 兼容时可替换
  代码页共享               不同程序间较难共享         可共享只读代码页

AI Infra 常见动态库包括：

``` text
libtorch.so
libtorch_cpu.so
libtorch_cuda.so
libcudart.so
libcublas.so
libnccl.so
```

## 2.6 Linux 库调试命令

``` bash
# 查看可执行文件的动态库依赖
ldd ./main

# 查看动态库依赖
ldd libmath_ops.so

# 查看动态库导出的符号
nm -D -C libmath_ops.so

# 查看 ELF 文件头
readelf -h libmath_ops.so

# 查看动态链接信息
readelf -d libmath_ops.so

# 查看静态库中包含的目标文件
ar -t libmath_ops.a
```

常见错误：

``` text
ImportError: libcudart.so.12: cannot open shared object file
```

通常表示动态链接器无法找到所需 CUDA 运行时库。

``` text
ImportError: undefined symbol: ...
```

可能是库版本不兼容、依赖缺失或 ABI 不匹配。

**ABI（Application Binary Interface）**
是二进制接口规范，涉及函数调用约定、符号命名、数据布局等。源代码接口相似，并不代表二进制层面一定兼容。

------------------------------------------------------------------------

# 三、CMake

## 3.1 为什么需要 CMake？

真实 AI Infra 项目可能包含：

-   大量 `.cpp`、`.h` 文件。
-   CUDA `.cu` 文件。
-   PyTorch、CUDA、NCCL 等第三方依赖。
-   多个动态库、静态库和可执行程序。
-   多组单元测试。

手动维护所有 `g++` 和 `nvcc` 命令很容易出错。

**CMake 是构建系统生成工具，不是编译器。** 它读取 `CMakeLists.txt`，生成
Makefile、Ninja 等构建系统文件，再由构建工具调用编译器。

``` text
CMakeLists.txt
      |
      v
    CMake
      |
      v
Makefile / Ninja
      |
      v
g++ / clang++ / nvcc
      |
      v
.so / .a / 可执行文件
```

  工具        作用
  ----------- ------------------------
  GCC / G++   C/C++ 编译工具链
  Clang       C/C++ 编译器工具链
  NVCC        NVIDIA CUDA 编译器驱动
  Make        根据 Makefile 执行构建
  Ninja       高效的构建任务执行工具
  CMake       配置工程、生成构建系统

## 3.2 第一个 CMake 项目

目录：

``` text
hello/
├── CMakeLists.txt
└── main.cpp
```

`main.cpp`：

``` cpp
#include <iostream>

int main() {
    std::cout << "Hello CMake!" << std::endl;
    return 0;
}
```

`CMakeLists.txt`：

``` cmake
cmake_minimum_required(VERSION 3.18)

project(HelloProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(hello main.cpp)
```

关键指令：

  指令                       作用
  -------------------------- ---------------------
  `cmake_minimum_required`   指定最低 CMake 版本
  `project`                  定义工程名称和语言
  `set`                      设置 CMake 变量
  `CMAKE_CXX_STANDARD`       指定 C++ 标准
  `add_executable`           定义可执行文件目标

推荐使用独立构建目录：

``` bash
cmake -S . -B build
cmake --build build -j 4
./build/hello
```

其中 `-S` 指定源代码目录，`-B` 指定构建目录。

传统 Makefile 流程也可以这样写：

``` bash
mkdir -p build
cd build
cmake ..
make -j4
./hello
```

## 3.3 工程目录组织

``` text
InfraProject/
├── CMakeLists.txt
├── include/
│   └── math_ops.h
├── src/
│   └── math_ops.cpp
├── app/
│   └── main.cpp
├── tests/
│   └── test_math.cpp
├── python/
│   └── bindings.cpp
├── build/
├── README.md
└── .gitignore
```

  目录         作用
  ------------ --------------------------
  `include/`   对外暴露的头文件
  `src/`       C++ 具体实现
  `app/`       可执行程序入口
  `tests/`     测试代码
  `python/`    Python 绑定代码
  `build/`     编译产生的中间文件和产物

源代码与构建产物分开，称为 Out-of-source Build。通常不把 `build/` 提交到
Git。

## 3.4 使用 CMake 创建静态库

``` cmake
cmake_minimum_required(VERSION 3.18)

project(InfraProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(math_ops STATIC
    src/math_ops.cpp
)

target_include_directories(math_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

add_executable(main
    app/main.cpp
)

target_link_libraries(main PRIVATE math_ops)
```

构建：

``` bash
cmake -S . -B build
cmake --build build -j4
./build/main
```

如果想生成动态库：

``` cmake
add_library(math_ops SHARED
    src/math_ops.cpp
)
```

## 3.5 PRIVATE、PUBLIC、INTERFACE

这三个关键字控制依赖和使用要求是否向下游传播。

``` cmake
target_link_libraries(B PRIVATE A)
target_link_libraries(B PUBLIC A)
target_link_libraries(B INTERFACE A)
```

  关键字        B 自己使用 A   B 的使用者继承 A 的使用要求
  ------------- -------------- -----------------------------
  `PRIVATE`     是             否
  `PUBLIC`      是             是
  `INTERFACE`   否             是

例如：

``` cmake
target_include_directories(math_ops PUBLIC include)
```

意味着 `math_ops` 自己和链接它的下游目标都能继承该头文件搜索路径。

注意：静态库的 `PRIVATE`
链接依赖仍可能因最终符号解析需要出现在下游链接命令中。不要简单理解为下游永远不需要链接该依赖。

## 3.6 常用 CMake 命令

  命令                             作用
  -------------------------------- ------------------
  `add_executable()`               创建可执行文件
  `add_library()`                  创建库
  `target_link_libraries()`        配置链接依赖
  `target_include_directories()`   配置头文件目录
  `target_compile_options()`       配置编译参数
  `target_compile_definitions()`   配置宏定义
  `find_package()`                 查找第三方依赖
  `add_subdirectory()`             添加子目录工程
  `set()`                          设置变量
  `option()`                       定义可选构建配置
  `install()`                      配置安装规则
  `add_test()`                     注册测试

现代 CMake 推荐围绕
Target（目标）组织依赖和编译属性，而不是全局堆叠编译选项。

## 3.7 Debug 与 Release

``` bash
# Debug
cmake -S . -B build_debug \
    -DCMAKE_BUILD_TYPE=Debug
cmake --build build_debug -j4

# Release
cmake -S . -B build_release \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build_release -j4

# RelWithDebInfo
cmake -S . -B build_rel \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build_rel -j4
```

  模式             常见用途
  ---------------- ----------------------------
  Debug            GDB 调试、检查逻辑
  Release          正式运行、性能测试
  RelWithDebInfo   性能分析，同时保留调试信息
  MinSizeRel       尽量减小程序体积

以上是 Makefile/Ninja 等常见单配置生成器的写法。

## 3.8 CMake 构建 CUDA 项目

``` cmake
cmake_minimum_required(VERSION 3.18)

project(CudaProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_demo main.cu)

target_link_libraries(cuda_demo PRIVATE
    CUDA::cudart
)
```

如果 CUDA Toolkit 位于 Conda
环境而非系统默认目录，可以根据实际安装路径指定：

``` bash
cmake -S . -B build \
    -DCMAKE_CUDA_COMPILER="$(which nvcc)" \
    -DCUDAToolkit_ROOT="$CONDA_PREFIX"
```

前提是环境中包含完整编译组件，且编译器与 Toolkit 版本兼容。

------------------------------------------------------------------------

# 四、Python 与 C++ 的交互方式

## 4.1 为什么 AI Infra 使用 Python + C++？

Python 适合快速开发、模型编排和业务接口；C++
适合底层内存管理、并行计算、性能敏感逻辑以及与 CUDA 的集成。

例如：

``` python
import torch

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")
c = torch.matmul(a, b)
```

用户调用的是 Python API，但矩阵乘法并不是由 Python 的 `for`
循环完成。实际计算由 PyTorch 的底层算子、CUDA 后端和 GPU Kernel 完成。

典型的简化调用路径：

``` text
Python API
    |
    v
Python / C++ Binding
    |
    v
ATen / Dispatcher
    |
    v
CUDA Backend
    |
    v
cuBLAS / CUDA Kernel
    |
    v
GPU
```

## 4.2 Python 调用 C++ 的常见方式

  方式                    原理                                  适用场景
  ----------------------- ------------------------------------- ------------------
  `ctypes`                调用 C ABI 动态库                     简单函数接口
  `cffi`                  通过 C 接口交互                       C 库封装
  Python C API            直接操作 CPython 对象                 底层扩展开发
  pybind11                用 C++ 模板封装接口                   C++ 函数、类绑定
  Cython                  将特定 Python/Cython 代码转成 C/C++   Python 代码加速
  PyTorch C++ Extension   构建 PyTorch C++/CUDA 扩展            自定义算子
  RPC / IPC               跨进程通信                            独立推理服务

当前阶段优先掌握：`ctypes` → `pybind11` → PyTorch C++/CUDA Extension。

## 4.3 使用 ctypes 调用 C++

`math_lib.cpp`：

``` cpp
extern "C" {

int add(int a, int b) {
    return a + b;
}

int multiply(int a, int b) {
    return a * b;
}

}
```

编译成动态库：

``` bash
g++ -O3 -shared -fPIC \
    math_lib.cpp -o libmath.so
```

Python 文件 `main.py`：

``` python
import ctypes

lib = ctypes.CDLL("./libmath.so")

lib.add.argtypes = [
    ctypes.c_int,
    ctypes.c_int
]
lib.add.restype = ctypes.c_int

result = lib.add(3, 5)
print(result)
```

运行：

``` bash
python main.py
```

输出：

``` text
8
```

## 4.4 extern "C" 是什么？

C++ 支持函数重载：

``` cpp
int add(int a, int b);
float add(float a, float b);
```

为了区分不同参数列表的函数，C++ 编译器通常会对符号名进行修饰（Name
Mangling）。

在常见 GCC/Linux ABI 下，`add(int, int)` 可能被修饰为类似 `_Z3addii`
的符号。

``` cpp
extern "C" int add(int a, int b);
```

指定 C 语言链接方式后，符号通常就是 `add`。

查看动态库符号：

``` bash
nm -D libmath.so
```

`extern "C"` 不会自动把 `std::vector`、C++ 类等复杂类型转换成 Python
类型。它主要解决链接符号命名和 C ABI 接口问题。

## 4.5 ctypes 的局限性

若要将下面的 C++ 类提供给 Python：

``` cpp
class MemoryPool {
public:
    MemoryPool(int size);
    void* allocate();
    void deallocate(void* ptr);
};
```

使用 `ctypes` 通常需要额外设计 C 风格接口，并手动处理：

-   对象创建和销毁。
-   指针类型转换。
-   对象生命周期。
-   异常处理。
-   容器与字符串转换。

pybind11 可以简化许多此类工作。

------------------------------------------------------------------------

# 五、pybind11 基础

## 5.1 什么是 pybind11？

pybind11 是一个轻量级、主要由头文件组成的 C++ 库，用于 Python 与 C++
之间的绑定。

它能够把 C++ 函数、类、对象和容器暴露给
Python，并处理常见类型转换和异常转换。

C++：

``` cpp
int add(int a, int b) {
    return a + b;
}
```

绑定后，Python 可以：

``` python
import cpp_ops
print(cpp_ops.add(3, 5))
```

## 5.2 安装开发环境

``` bash
conda activate infraLearning

python -m pip install pybind11 pytest
```

检查环境：

``` bash
python --version
g++ --version
cmake --version
python -m pybind11 --includes
python -m pybind11 --cmakedir
```

如果环境没有 CMake/Ninja：

``` bash
conda install -c conda-forge cmake ninja
```

今天的实验只使用 CPU。

## 5.3 使用 pybind11 封装函数

目录：

``` text
pybind_demo/
├── CMakeLists.txt
├── bindings.cpp
└── main.py
```

`bindings.cpp`：

``` cpp
#include <pybind11/pybind11.h>

namespace py = pybind11;

int add(int a, int b) {
    return a + b;
}

int multiply(int a, int b) {
    return a * b;
}

PYBIND11_MODULE(cpp_ops, m) {
    m.doc() = "My first C++ Python module";

    m.def("add", &add);
    m.def("multiply", &multiply);
}
```

`PYBIND11_MODULE(cpp_ops, m)` 定义 Python 扩展模块：

-   `cpp_ops`：模块名称。
-   `m`：用于注册模块内容的模块对象。

`m.def("add", &add)` 把 C++ 函数指针绑定为 Python 模块中的 `add` 函数。

也可以指定参数名称和默认参数：

``` cpp
m.def(
    "add",
    &add,
    "Add two integers",
    py::arg("a"),
    py::arg("b") = 10
);
```

Python 可调用：

``` python
cpp_ops.add(5)
cpp_ops.add(a=3, b=7)
help(cpp_ops.add)
```

## 5.4 用 CMake 编译 pybind11 模块

`CMakeLists.txt`：

``` cmake
cmake_minimum_required(VERSION 3.18)

project(PybindDemo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED
    COMPONENTS Interpreter Development.Module
)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(cpp_ops bindings.cpp)
```

编译：

``` bash
cmake -S . -B build \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DPython_EXECUTABLE="$(which python)" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build -j4
```

生成的文件名称类似：

``` text
cpp_ops.cpython-312-x86_64-linux-gnu.so
```

具体名称取决于 Python 版本、操作系统和架构。

`main.py`：

``` python
import cpp_ops

print(cpp_ops.add(3, 5))
print(cpp_ops.multiply(3, 5))
```

运行：

``` bash
PYTHONPATH=build python main.py
```

预期输出：

``` text
8
15
```

## 5.5 Python 导入 C++ 模块时发生了什么？

``` text
import cpp_ops
      |
      v
Python 在 sys.path 中搜索扩展模块
      |
      v
加载 cpp_ops.cpython-xxx.so 及其依赖
      |
      v
调用 PyInit_cpp_ops 初始化入口
      |
      v
执行 PYBIND11_MODULE 中的注册逻辑
      |
      v
Python 可以调用 cpp_ops.add(...)
```

检查初始化符号：

``` bash
nm -D build/cpp_ops*.so | grep PyInit
```

通常能看到：

``` text
PyInit_cpp_ops
```

查看动态库依赖：

``` bash
ldd build/cpp_ops*.so
```

## 5.6 使用 pybind11 封装 C++ 类

``` cpp
#include <pybind11/pybind11.h>
#include <vector>
#include <cstddef>

namespace py = pybind11;

class Buffer {
private:
    std::vector<float> data_;

public:
    explicit Buffer(size_t size)
        : data_(size, 0.0f) {}

    void set(size_t index, float value) {
        data_.at(index) = value;
    }

    float get(size_t index) const {
        return data_.at(index);
    }

    size_t size() const {
        return data_.size();
    }

    void clear() {
        for (auto& value : data_) {
            value = 0.0f;
        }
    }
};

PYBIND11_MODULE(cpp_ops, m) {
    py::class_<Buffer>(m, "Buffer")
        .def(py::init<size_t>())
        .def("set", &Buffer::set)
        .def("get", &Buffer::get)
        .def("size", &Buffer::size)
        .def("clear", &Buffer::clear);
}
```

Python 调用：

``` python
import cpp_ops

buf = cpp_ops.Buffer(1024)

buf.set(0, 3.14)
buf.set(1, 6.28)

print(buf.get(0))
print(buf.get(1))
print(buf.size())

buf.clear()
print(buf.get(0))
```

关键语法：

-   `py::class_<Buffer>(m, "Buffer")`：注册 Python 类。
-   `.def(py::init<size_t>())`：绑定构造函数。
-   `.def("set", &Buffer::set)`：绑定成员函数。

Python 对象包装 C++ 实例；本例中 C++ `vector` 的资源由 RAII
管理，pybind11 管理绑定对象的生命周期。

## 5.7 Python 与 C++ 类型转换

  Python 类型       常见 C++ 类型
  ----------------- ----------------------------------
  `int`             `int`、`int64_t` 等
  `float`           `float`、`double`
  `bool`            `bool`
  `str`             `std::string`
  `list`            `std::vector`
  `dict`            `std::map`、`std::unordered_map`
  `set`             `std::set`
  `tuple`           `std::tuple`
  `numpy.ndarray`   `py::array`、`py::array_t`

使用 STL 容器转换时添加：

``` cpp
#include <pybind11/stl.h>
```

示例：

``` cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>

namespace py = pybind11;

float sum_vector(const std::vector<float>& data) {
    float result = 0.0f;
    for (float value : data) {
        result += value;
    }
    return result;
}

PYBIND11_MODULE(cpp_ops, m) {
    m.def("sum_vector", &sum_vector);
}
```

Python：

``` python
import cpp_ops

data = [1.0, 2.0, 3.0, 4.0]
print(cpp_ops.sum_vector(data))
```

输出：

``` text
10.0
```

**重要：Python list 转换为 `std::vector` 通常会创建新的 C++
容器并复制元素。** 即使 C++ 参数是
`const std::vector<float>&`，也不能消除这次跨语言转换。

## 5.8 零拷贝与 NumPy Buffer

假设有一亿个 FP32 元素，仅数据本身就约 400
MB。每次跨语言调用都复制完整数据，可能浪费大量内存带宽。

如果 NumPy 数组的 dtype、布局、连续性等条件满足，可以让 C++
直接访问其底层内存。

``` cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

double sum_array(
    py::array_t<float, py::array::c_style> array
) {
    auto buf = array.request();

    if (buf.ndim != 1) {
        throw py::value_error("Expected a 1D array");
    }

    const float* ptr =
        static_cast<const float*>(buf.ptr);

    double result = 0.0;

    for (py::ssize_t i = 0; i < buf.size; ++i) {
        result += ptr[i];
    }

    return result;
}

PYBIND11_MODULE(cpp_ops, m) {
    m.def(
        "sum_array",
        &sum_array,
        py::arg("array").noconvert()
    );
}
```

Python：

``` python
import numpy as np
import cpp_ops

data = np.arange(1_000_000, dtype=np.float32)
print(cpp_ops.sum_array(data))
```

常用 Buffer 信息：

  属性             作用
  ---------------- ----------------
  `buf.ptr`        数据起始地址
  `buf.size`       元素总数
  `buf.ndim`       数组维度数
  `buf.shape`      各维度大小
  `buf.strides`    各维度字节步长
  `buf.itemsize`   单个元素字节数

零拷贝访问必须保证：

-   dtype 与 C++ 期望类型一致。
-   内存布局符合代码假设。
-   对象生命周期覆盖访问期间。
-   不在对象销毁后继续使用裸指针。
-   GPU Tensor 的设备指针不能直接当成 CPU 指针解引用。

## 5.9 GIL：Python 与 C++ 多线程

GIL 是 Global Interpreter Lock（全局解释器锁）。

在常规启用 GIL 的 CPython
解释器中，同一解释器内通常只有一个线程能在某一时刻执行 Python 字节码。

**pybind11 默认不会自动释放 GIL。**

如果 C++ 函数只做纯 C++ 计算，不访问 Python 对象，可以显式释放 GIL：

``` cpp
#include <pybind11/pybind11.h>
#include <cmath>
#include <cstdint>

namespace py = pybind11;

double heavy_compute(int64_t n) {
    double result = 0.0;

    for (int64_t i = 0; i < n; ++i) {
        result += std::sqrt(static_cast<double>(i));
    }

    return result;
}

PYBIND11_MODULE(cpp_ops, m) {
    m.def(
        "heavy_compute",
        &heavy_compute,
        py::call_guard<py::gil_scoped_release>()
    );
}
```

也可以使用作用域：

``` cpp
{
    py::gil_scoped_release release;

    // 只执行不依赖 Python API 的 C++ 工作
}
// 作用域结束后重新获取 GIL
```

注意：

-   释放 GIL 后不能随意访问 Python 对象或调用要求持有 GIL 的 Python
    API。
-   C++ 代码必须自行保证线程安全。
-   GIL 不能替代 C++ 的 `mutex`、`atomic` 等同步机制。

## 5.10 pybind11 对象生命周期

返回 C++ 指针时，需要明确对象所有权由谁负责。

常见 Return Value Policy：

  策略                   含义
  ---------------------- ------------------------------------
  `copy`                 复制对象
  `move`                 移动对象
  `reference`            Python 引用对象，但不接管所有权
  `take_ownership`       Python 接管对象所有权
  `reference_internal`   引用对象，并维持相关父对象生命周期

例如：

``` cpp
m.def(
    "get_buffer",
    &get_buffer,
    py::return_value_policy::reference
);
```

意味着 Python 不负责释放返回对象，原对象必须在 Python
使用它期间保持有效。

生命周期处理错误可能导致：

-   Double Free：重复释放。
-   Use After Free：释放后继续访问。
-   Memory Leak：内存泄漏。
-   Dangling Pointer：悬空指针。

## 5.11 pybind11 与 PyTorch C++ Extension

pybind11 是通用的 Python/C++ 绑定工具。PyTorch C++ Extension 则提供针对
PyTorch 生态的扩展构建能力。

Python 中可以使用：

``` python
from torch.utils.cpp_extension import load

module = load(
    name="my_ops",
    sources=["ops.cpp"],
    verbose=True
)
```

C++ 侧常见头文件：

``` cpp
#include <torch/extension.h>
```

PyTorch 还提供 `TORCH_LIBRARY`、`TORCH_LIBRARY_IMPL`
等算子注册机制，可以将自定义 CPU/CUDA 实现接入 Dispatcher。

因此，PyTorch 自定义算子并不等于"全部通过 pybind11
暴露"；算子注册机制也是重要路径。

------------------------------------------------------------------------

# 六、单元测试

## 6.1 什么是单元测试？

单元测试是针对相对独立的最小功能单元进行自动化验证。

例如：

``` cpp
int add(int a, int b) {
    return a + b;
}
```

可以检查：

``` cpp
assert(add(1, 2) == 3);
assert(add(-1, 1) == 0);
assert(add(0, 0) == 0);
```

AI Infra 常见测试对象：

  模块               测试内容
  ------------------ --------------------------------
  内存池             分配、释放、内存耗尽、重复利用
  线程池             任务执行、线程退出、异常处理
  线程安全队列       并发读写、空队列、阻塞唤醒
  KV Cache Manager   Block 分配、回收、引用计数
  CUDA Kernel        数值正确性、边界条件
  Python Binding     类型转换、异常传播、生命周期
  Scheduler          请求调度、资源限制、状态转换

## 6.2 测试类型

``` text
          /\
         /  \       端到端测试（E2E）
        /----\      完整系统流程
       /      \
      /--------\    集成测试
     /          \   多模块协同
    /------------\
   /              \ 单元测试
  /________________\ 独立函数、类、算法
```

通常单元测试数量最多、执行速度最快；集成测试检查模块协作；端到端测试验证完整业务流程。

## 6.3 使用 assert 编写测试

`test_math.cpp`：

``` cpp
#include <cassert>
#include <iostream>
#include "math_ops.h"

void test_add() {
    assert(add(1, 2) == 3);
    assert(add(-1, 1) == 0);
    assert(add(0, 0) == 0);
}

void test_multiply() {
    assert(multiply(3, 4) == 12);
    assert(multiply(0, 5) == 0);
    assert(multiply(-2, 3) == -6);
}

int main() {
    test_add();
    test_multiply();

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
```

编译：

``` bash
g++ -std=c++17 \
    -Iinclude \
    tests/test_math.cpp \
    src/math_ops.cpp \
    -o test_math

./test_math
```

注意：定义 `NDEBUG` 时 `assert` 会被禁用，Release
构建通常会定义该宏。因此，大型工程不应把 `assert` 当成唯一测试机制。

## 6.4 使用 CTest

在 `CMakeLists.txt` 中添加：

``` cmake
enable_testing()

add_executable(test_math
    tests/test_math.cpp
)

target_link_libraries(test_math PRIVATE
    math_ops
)

add_test(
    NAME MathTest
    COMMAND test_math
)
```

运行：

``` bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Debug

cmake --build build -j4

ctest --test-dir build --output-on-failure
```

CTest 是测试管理和执行工具，不是完整的 C++
断言框架。它根据测试进程退出状态等条件判断测试是否通过。

## 6.5 Google Test

Google Test（GTest）是常见的 C++ 单元测试框架。

``` cpp
#include <gtest/gtest.h>
#include "math_ops.h"

TEST(MathTest, AddPositiveNumbers) {
    EXPECT_EQ(add(3, 4), 7);
}

TEST(MathTest, AddNegativeNumbers) {
    EXPECT_EQ(add(-3, -4), -7);
}

TEST(MathTest, MultiplyByZero) {
    EXPECT_EQ(multiply(3, 0), 0);
}

TEST(MathTest, MultiplyNegativeNumbers) {
    EXPECT_EQ(multiply(-3, -4), 12);
}
```

常用断言：

  断言                     含义
  ------------------------ ------------------------
  `EXPECT_EQ(a, b)`        判断相等
  `EXPECT_NE(a, b)`        判断不相等
  `EXPECT_TRUE(a)`         判断为真
  `EXPECT_FALSE(a)`        判断为假
  `EXPECT_NEAR(a,b,tol)`   判断浮点误差范围
  `EXPECT_THROW()`         判断是否抛出指定异常
  `ASSERT_EQ(a, b)`        失败后终止当前测试函数

区别：

-   `EXPECT` 失败后，当前测试函数仍可继续执行。
-   `ASSERT` 失败后，终止当前测试函数。

CMake 示例：

``` cmake
find_package(GTest REQUIRED)

add_executable(test_math
    tests/test_math.cpp
)

target_link_libraries(test_math PRIVATE
    math_ops
    GTest::gtest_main
)

enable_testing()

include(GoogleTest)
gtest_discover_tests(test_math)
```

## 6.6 Python pytest

Python 测试 C++ 扩展也非常常见。

``` python
import cpp_ops

def test_add():
    assert cpp_ops.add(1, 2) == 3

def test_add_negative():
    assert cpp_ops.add(-1, -2) == -3

def test_multiply():
    assert cpp_ops.multiply(3, 4) == 12
```

保存为 `test_cpp_ops.py`：

``` bash
PYTHONPATH=build python -m pytest -v
```

参数化测试：

``` python
import pytest
import cpp_ops

@pytest.mark.parametrize(
    "a,b,expected",
    [
        (1, 2, 3),
        (-1, 1, 0),
        (0, 0, 0),
        (-3, -4, -7),
    ]
)
def test_add(a, b, expected):
    assert cpp_ops.add(a, b) == expected
```

测试深度学习算子时，参数化测试可以覆盖：

-   Batch Size。
-   Sequence Length。
-   Hidden Size。
-   数据类型。
-   Tensor Layout。
-   CPU/GPU 设备。

## 6.7 AI Infra 中的浮点计算测试

不要简单使用严格相等：

``` python
assert output == expected
```

浮点计算存在舍入误差。可以使用 PyTorch 的参考实现和误差容忍度：

``` python
import torch

expected = torch.softmax(x, dim=-1)
output = my_cuda_softmax(x)

torch.testing.assert_close(
    output,
    expected,
    rtol=1e-4,
    atol=1e-5
)
```

-   `rtol`：相对误差容忍度。
-   `atol`：绝对误差容忍度。

容忍度应根据算子、数据类型和精度要求设定，不应所有算子都使用同一数值。

------------------------------------------------------------------------

# 七、Day 5 综合工程实验

目标：完成一个完整的 C++ 工程，包含静态库、pybind11 模块、CTest 和
pytest。

## 7.1 项目结构

``` text
Day05/
├── CMakeLists.txt
├── include/
│   └── math_ops.h
├── src/
│   └── math_ops.cpp
├── python/
│   └── bindings.cpp
├── tests/
│   ├── test_math.cpp
│   └── test_cpp_ops.py
└── build/
```

创建目录：

``` bash
mkdir -p Day05/{include,src,python,tests}
cd Day05
```

## 7.2 C++ 头文件

`include/math_ops.h`：

``` cpp
#pragma once

#include <vector>

int add(int a, int b);
int multiply(int a, int b);

double sum_vector(
    const std::vector<float>& data
);
```

## 7.3 C++ 实现

`src/math_ops.cpp`：

``` cpp
#include "math_ops.h"

int add(int a, int b) {
    return a + b;
}

int multiply(int a, int b) {
    return a * b;
}

double sum_vector(
    const std::vector<float>& data
) {
    double result = 0.0;

    for (float value : data) {
        result += value;
    }

    return result;
}
```

## 7.4 Python 绑定

`python/bindings.cpp`：

``` cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "math_ops.h"

namespace py = pybind11;

PYBIND11_MODULE(cpp_ops, m) {
    m.doc() = "AI Infra C++ Extension";

    m.def("add", &add);
    m.def("multiply", &multiply);
    m.def("sum_vector", &sum_vector);
}
```

## 7.5 C++ 测试

`tests/test_math.cpp`：

``` cpp
#include <iostream>
#include <vector>
#include "math_ops.h"

int main() {
    if (add(3, 4) != 7) {
        std::cerr << "Add test failed" << std::endl;
        return 1;
    }

    if (multiply(3, 4) != 12) {
        std::cerr << "Multiply test failed" << std::endl;
        return 1;
    }

    std::vector<float> data = {1.0f, 2.0f, 3.0f};

    if (sum_vector(data) != 6.0) {
        std::cerr << "Sum test failed" << std::endl;
        return 1;
    }

    std::cout << "All C++ tests passed!" << std::endl;
    return 0;
}
```

这里不使用 `assert`，使测试在 Release 模式下也能执行检查。

## 7.6 Python 测试

`tests/test_cpp_ops.py`：

``` python
import pytest
import cpp_ops

@pytest.mark.parametrize(
    "a,b,expected",
    [
        (3, 4, 7),
        (-1, 1, 0),
        (0, 0, 0),
    ]
)
def test_add(a, b, expected):
    assert cpp_ops.add(a, b) == expected

def test_multiply():
    assert cpp_ops.multiply(3, 4) == 12

def test_sum_vector():
    assert cpp_ops.sum_vector(
        [1.0, 2.0, 3.0]
    ) == pytest.approx(6.0)

def test_empty_vector():
    assert cpp_ops.sum_vector([]) == 0.0

def test_invalid_type():
    with pytest.raises(TypeError):
        cpp_ops.add("abc", 1)
```

## 7.7 完整 CMakeLists.txt

``` cmake
cmake_minimum_required(VERSION 3.18)

project(Day05 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python REQUIRED
    COMPONENTS Interpreter Development.Module
)

find_package(pybind11 CONFIG REQUIRED)

# C++ 静态库
add_library(math_ops STATIC
    src/math_ops.cpp
)

target_include_directories(math_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# 静态库将链接进 Python 的共享模块，需要 PIC
set_target_properties(math_ops PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# Python 扩展模块
pybind11_add_module(cpp_ops
    python/bindings.cpp
)

target_link_libraries(cpp_ops PRIVATE
    math_ops
)

# C++ 测试
enable_testing()

add_executable(test_math
    tests/test_math.cpp
)

target_link_libraries(test_math PRIVATE
    math_ops
)

add_test(
    NAME MathTest
    COMMAND test_math
)
```

`POSITION_INDEPENDENT_CODE ON` 让静态库生成位置无关代码，便于链接到
Python `.so` 扩展模块。

## 7.8 编译与运行

``` bash
conda activate infraLearning

python -m pip install pybind11 pytest

cmake -S . -B build \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DPython_EXECUTABLE="$(which python)" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build -j4
```

运行 C++ 测试：

``` bash
ctest --test-dir build --output-on-failure
```

运行 Python 测试：

``` bash
PYTHONPATH=build python -m pytest tests -v
```

预期结果：

``` text
C++ tests: 100% tests passed
Python tests: all tests passed
```

最终主要产物：

``` text
build/
├── libmath_ops.a
├── cpp_ops.cpython-xxx.so
├── test_math
└── compile_commands.json
```

`compile_commands.json` 记录编译命令，可以供 clangd
等工具用于代码补全和源码跳转。

------------------------------------------------------------------------

# 八、性能实验：Python 与 C++ 的计算效率

使用综合工程中的 `cpp_ops.sum_vector`，比较 Python 循环、Python 内置
`sum` 和 C++ 实现。

`benchmark.py`：

``` python
import time
import cpp_ops

N = 1_000_000
data = [1.0] * N

def python_sum(data):
    result = 0.0
    for value in data:
        result += value
    return result

def benchmark(name, func, repeat=10):
    for _ in range(3):
        func()

    start = time.perf_counter()

    for _ in range(repeat):
        result = func()

    elapsed = (
        time.perf_counter() - start
    ) / repeat

    print(
        f"{name:20s} "
        f"{elapsed * 1000:.3f} ms "
        f"result={result}"
    )

    return elapsed

t1 = benchmark(
    "Python loop",
    lambda: python_sum(data)
)

t2 = benchmark(
    "Python built-in sum",
    lambda: sum(data)
)

t3 = benchmark(
    "C++ pybind11",
    lambda: cpp_ops.sum_vector(data)
)

print(f"Speedup: {t1 / t3:.2f}x")
```

运行：

``` bash
PYTHONPATH=build python benchmark.py
```

C++ 不一定比 Python 内置 `sum` 更快。跨语言调用的总时间可以粗略理解为：

\[ T\_{`\text{total}`{=tex}} = T\_{`\text{binding}`{=tex}} +
T\_{`\text{conversion}`{=tex}} + T\_{`\text{compute}`{=tex}} +
T\_{`\text{return}`{=tex}} \]

优化时需要考虑：

-   减少 Python 与 C++ 的频繁交互。
-   将小任务合并为批量任务。
-   减少不必要的数据转换和拷贝。
-   复用已分配内存。
-   在适当场景释放 GIL。
-   从端到端角度分析性能瓶颈。

高性能 Kernel 不一定自动带来高性能推理系统。

------------------------------------------------------------------------

# 九、常见工程错误及排查方法

  ----------------------------------------------------------------------------------------
  报错                               可能原因                     排查方法
  ---------------------------------- ---------------------------- ------------------------
  `fatal error: xxx.h`               找不到头文件                 检查 include 路径

  `undefined reference`              链接缺少符号                 检查链接库，使用 `nm`

  `cannot find -lxxx`                找不到库                     检查库目录和 CMake 配置

  `cannot open shared object file`   运行时找不到动态库           使用 `ldd`、`readelf`

  `undefined symbol`                 符号缺失或 ABI 不匹配        检查依赖版本和导出符号

  `No module named xxx`              Python 找不到模块            检查 `sys.path`

  `PyInit_xxx` 错误                  模块名和初始化函数不匹配     检查 `PYBIND11_MODULE`

  `recompile with -fPIC`             位置无关代码配置问题         开启 PIC

  `GLIBCXX_x.x.x not found`          C++ 运行库版本不兼容         检查 `libstdc++.so`

  `Segmentation fault`               非法内存访问或生命周期错误   使用 GDB、ASan
  ----------------------------------------------------------------------------------------

常用排查命令：

``` bash
which python
which g++
which cmake
which nvcc

python -c "import sys; print(sys.executable)"
python -c "import sys; print(sys.path)"

python -m pybind11 --cmakedir

ldd build/cpp_ops*.so
nm -D -C build/cpp_ops*.so

cmake --build build --verbose
```

如果更换了编译器、Python 环境或依赖库路径，而 CMake
仍使用旧配置，可以删除构建目录并重新配置，避免旧的 `CMakeCache.txt`
干扰。

------------------------------------------------------------------------

# 十、vLLM 源码阅读任务

## 10.1 今天建议固定的 vLLM 版本

**今天以源码阅读为主，建议固定使用 `v0.35.0`。** 这是截至 2026-12-16
的最新正式 Release Tag，发布于 2026-12-08。使用固定 tag 而不是
`main`，可以让后续几天的源码路径、实现细节和讨论保持一致。

克隆指定版本：

``` bash
git clone --depth 1 --branch v0.35.0 \\
    https://github.com/vllm-project/vllm.git vllm-v0.35.0

cd vllm-v0.35.0

# 确认当前检出的 tag
git describe --tags --exact-match
```

预期看到：

``` text
v0.35.0
```

今天只需要阅读源码，不必为了这项任务完整编译 vLLM。vLLM 的正式构建会涉及
CMake、C++、CUDA、PyTorch、GPU
架构和第三方依赖的版本匹配；不要把教学小工程的 CMake 配置直接套到整个
vLLM 项目。

**结合本机环境的提醒：** 你之前检查到的 NVIDIA Driver 报告 CUDA 13.0，而
v0.35.0 的发布说明列出的默认 PyPI wheel 对应 CUDA 13.2。因此，`v0.35.0`
适合作为今天的源码阅读版本，但不要据此直接在当前环境安装或编译它。若后续要在现有
CUDA 13.0 环境中实际运行，可以另行评估 CUDA 13.0 对应的 vLLM `v0.31.0`
发行包及其 PyTorch/Python 依赖；运行版本应以完整兼容性检查为准。

版本参考： - [vLLM v0.35.0 官方
Release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) -
[vLLM v0.31.0 官方
Release](https://github.com/vllm-project/vllm/releases/tag/v0.31.0) -
[vLLM V1 架构文档](https://docs.vllm.ai/en/stable/design/arch_overview/)

## 10.1 今天的阅读目标

今天不要求看懂 CUDA Kernel 的具体实现，主要理解大型 AI Infra
工程如何组织构建、扩展和测试。

推荐观察：

  --------------------------------------------------------------------------
  文件/目录                       阅读目标
  ------------------------------- ------------------------------------------
  `CMakeLists.txt`                整体构建配置、语言标准、编译选项、目标

  `cmake/`                        CMake 辅助函数与依赖管理

  `csrc/`                         C++ 和 CUDA 实现

  `setup.py` / `pyproject.toml`   Python 安装与扩展构建关系

  `vllm/_custom_ops.py`           Python
                                  侧自定义算子封装（若该版本存在对应路径）

  `tests/`                        测试代码组织

  C++/CUDA 注册文件               观察算子如何注册到 PyTorch
  --------------------------------------------------------------------------

不要假设某个历史文件名在所有版本中都存在。先用 `find`、`rg`
搜索实际代码位置。

## 10.2 搜索命令

在 vLLM 仓库根目录运行：

``` bash
# 找构建文件
find . -maxdepth 3 \
    \( -name "CMakeLists.txt" -o -name "*.cmake" \)

# 查找 CMake 关键指令
rg -n \
    "add_library|add_executable|find_package|target_link_libraries|pybind11_add_module" \
    CMakeLists.txt cmake

# 查找 Python Binding
rg -n "PYBIND11_MODULE|pybind11" csrc cmake

# 查找 PyTorch 算子注册
rg -n "TORCH_LIBRARY|TORCH_LIBRARY_IMPL|TORCH_LIBRARY_FRAGMENT" csrc

# 查找 Python 侧算子调用
rg -n "torch\\.ops|_custom_ops" vllm
```

## 10.3 重点理解的调用关系

``` text
vLLM Python 上层代码
        |
        v
Python 自定义算子封装
        |
        v
PyTorch Dispatcher / Binding
        |
        v
C++ / CUDA 实现
        |
        v
GPU Kernel
```

这是用于理解系统的简化图。实际 vLLM
不同算子可能采用不同注册、分发和调用路径，不要假设所有算子都经过同一个
pybind11 模块。

## 10.4 今日源码阅读记录

建议针对实际读到的文件填写：

  问题                             记录
  -------------------------------- ------
  vLLM 使用什么 C++ 标准？         
  CMake 最低版本是多少？           
  如何发现 CUDA 编译器？           
  如何设置 GPU 架构？              
  定义了哪些 C++/CUDA 构建目标？   
  哪些目标会生成 `.so`？           
  Python 侧如何调用自定义算子？    
  算子如何注册到 PyTorch？         
  测试代码放在哪里？               
  构建时有哪些第三方依赖？         

------------------------------------------------------------------------

# 十一、Day 5 学习时间安排

建议总计 5.5 小时：

  时间     学习内容
  -------- ----------------------------
  60 min   编译、链接、静态库、动态库
  60 min   CMake 工程构建
  30 min   ctypes 实验
  90 min   pybind11 和综合工程
  45 min   单元测试与性能实验
  30 min   vLLM 源码阅读
  15 min   知识复盘

## 推荐资料

  ----------------------------------------------------------------------------------------------------
  资料                                                                           优先级
  ------------------------------------------------------------------------------ ---------------------
  [CMake                                                                         必看
  官方教程](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)       

  [pybind11 基础文档](https://pybind11.readthedocs.io/en/stable/basics.html)     必看

  [pybind11 类型转换](https://pybind11.readthedocs.io/en/stable/advanced/cast/)  重点

  [Google Test Primer](https://google.github.io/googletest/primer.html)          了解

  [pytest 官方文档](https://docs.pytest.org/)                                    重点

  [PyTorch C++/CUDA                                                              提前了解
  自定义算子](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)   

  [vLLM GitHub](https://github.com/vllm-project/vllm)                            源码阅读
  ----------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

# 十二、大厂 AI Infra 实习常见面试题

### 1. C++ 从源代码到可执行文件经历了哪些阶段？

预处理、编译、汇编、链接。预处理展开头文件和宏，编译生成汇编，汇编生成目标文件，链接解析符号并生成最终产物。

### 2. 静态库和动态库有什么区别？

静态库中需要的目标代码通常在链接阶段合入最终产物；动态库作为独立共享对象，在程序加载或运行期间使用。两者在部署、内存共享和更新方式上有差异。

### 3. CMake、Make、G++ 有什么区别？

CMake 生成构建系统；Make 根据构建规则执行任务；G++ 负责驱动 C++
编译和链接。

### 4. 为什么生成动态库常需要 `-fPIC`？

生成位置无关代码，使代码能够在不同虚拟地址加载，并减少不必要的代码段重定位。

### 5. Python 如何调用 C++ 函数？

可以通过 C ABI 或 Python 扩展模块等方式。以 pybind11 为例，Python
导入共享对象后，模块初始化函数完成绑定注册；调用时进行参数转换、执行 C++
函数，再转换返回值。

### 6. pybind11 是否会自动释放 GIL？

默认不会。纯 C++ 计算可以使用 `gil_scoped_release` 等机制显式释放
GIL，但释放期间不能随意访问 Python 对象。

### 7. Python list 转换成 `std::vector` 是否存在数据拷贝？

存在。自动转换通常会构造新的 C++ 容器，即使函数接受 `const`
引用也无法消除跨语言转换。

### 8. 如何实现 Python 与 C++ 的零拷贝？

通过 NumPy Buffer、Tensor
数据指针或其他共享内存接口访问已有内存，同时保证类型、设备、布局和对象生命周期正确。

### 9. ABI 和 API 有什么区别？

API 描述源代码层面的调用接口；ABI
描述二进制层面的接口约定，包括数据布局、符号名称和调用约定等。

### 10. 如何验证自己实现的 CUDA 算子正确性？

使用可靠参考实现（例如 PyTorch
标准算子），比较不同形状、数据类型和边界输入的结果，并根据精度要求设置合理误差容忍度。

### 11. 为什么 C++ 实现不一定比 Python 实现快？

跨语言调用、数据转换、内存拷贝、任务粒度、算法实现、编译优化和内存访问方式都会影响最终性能。

### 12. 如何排查 Python 导入 C++ 扩展时报 `undefined symbol`？

检查扩展依赖的库版本，使用 `ldd`、`nm`、`readelf` 确认依赖和符号，并检查
Python、PyTorch、编译器及 C++ ABI 是否兼容。

------------------------------------------------------------------------

# 十三、Day 5 学习验收清单

-   [ ] 能解释 C++ 编译的四个阶段。
-   [ ] 能手动创建静态库 `.a` 和动态库 `.so`。
-   [ ] 能使用 `nm`、`ldd` 查看符号和动态库依赖。
-   [ ] 能独立编写多文件 CMake 工程。
-   [ ] 理解 `PUBLIC`、`PRIVATE`、`INTERFACE`。
-   [ ] 能使用 ctypes 调用 C++ 函数。
-   [ ] 能使用 pybind11 封装 C++ 函数。
-   [ ] 能使用 pybind11 封装 C++ 类。
-   [ ] 理解 GIL、数据拷贝和对象生命周期。
-   [ ] 能通过 CTest 和 pytest 完成测试。
-   [ ] 完成 Day05 综合工程。
-   [ ] 了解 vLLM Python 与 C++/CUDA 的接口组织。

## 最重要的总结

今天最重要的是建立完整的工程思维：

前几天学习的内存池、RAII、线程池、线程安全队列，都可以作为底层 C++
模块，通过 CMake 构建成库，再通过 pybind11 暴露给
Python，最后通过单元测试验证正确性。

当你能够独立完成这套流程，后续学习 CUDA 编程、PyTorch
自定义算子、算子优化以及 vLLM
底层源码时，就不容易被编译、链接和跨语言接口这些工程问题卡住。
