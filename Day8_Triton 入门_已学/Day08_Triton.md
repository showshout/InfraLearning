# Day 8｜Triton 入门

**AI Infra · 大模型推理方向**　|　前置知识：PyTorch Tensor、CUDA 的 Grid / Block / Thread、GPU 内存层次

给一个长度为 10 的向量，每次让一个 Program 处理 4 个位置。最后一个 Program 会算出索引 8、9、10、11，只有前两个有效。**怎样让 GPU 只读写前两个位置？如果还要对这四个位置求和或求最大值，另外两个位置应该填什么？** 这两个问题串起了今天的主要内容。

## 学习路线

| 阶段 | 内容 | 能独立完成的事 |
|---|---|---|
| 01　理解执行模型 | Program、数据块、Warp、Thread | 分清数据量与线程数 |
| 02　跟踪一次访存 | `tl.arange`、指针、Mask、`tl.load`、`tl.store` | 手算最后一个 Program 读写哪些位置 |
| 03　理解归约 | `tl.sum`、`tl.max`、`axis` | 解释为什么一行由一个 Program 处理很方便 |
| 04　接入 PyTorch | JIT、Grid、Stride、自动求导 | 写出当前算子的 Python 调用接口 |
| 05　动手实验 | Vector Add、Row Sum、Fused Softmax | 用 PyTorch 参考结果检查正确性 |
| 06　测量与复习 | 有效带宽、参数调优、速查、自测 | 用数据解释不同配置的表现 |

> **读 Kernel 的顺序**　找到 Program ID，算出它负责的索引，确定有效位置，读入数据，执行计算，最后核对写回地址。

## 1. Program 和 Block 到底指什么

这里的 Triton 指用 Python 语法编写 GPU Kernel 的语言和编译器，与 NVIDIA Triton Inference Server 是两个不同的项目。PyTorch 负责管理 Tensor 和显存，Triton 负责描述并编译其中一段 GPU 计算。

### 1.1 同一个向量加法的两种写法

计算 `C[i] = A[i] + B[i]`。在常见的 CUDA C++ 写法中，先为**当前线程**计算一个标量索引。

```cpp
__global__ void add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

在 Triton 中，先为**当前 Program** 生成一组索引。下面是 Kernel 内部的核心片段，完整实现见实验一。

```python
pid = tl.program_id(0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < N
a = tl.load(A + offsets, mask=mask, other=0.0)
b = tl.load(B + offsets, mask=mask, other=0.0)
tl.store(C + offsets, a + b, mask=mask)
```

这里 `pid` 是标量，`offsets`、`mask`、`a`、`b` 都是长度为 `BLOCK_SIZE` 的逻辑张量。编译器决定各个元素由哪些线程处理。CUDA 也允许每个线程处理多个元素，上面的例子只是最常见的入门写法。

### 1.2 从代码到硬件

| 名称 | 含义 | 本例中的角色 |
|---|---|---|
| Grid | 一次发射的所有 Program 实例组成的索引空间 | 决定启动多少个 Program |
| Program instance | 同一段 Kernel 代码的一次执行实例 | 根据自己的 ID 选择数据区间 |
| Tile / 数据块 | 一次要处理的一组逻辑数据 | 向量的一段、矩阵的一行或一个子矩阵 |
| `BLOCK_SIZE` | 开发者在例子中取的参数名 | 当前一维数据块包含多少个位置 |
| CUDA Thread Block / CTA | 一组可以协作的逻辑线程 | 普通单 CTA 模式下，一个 Program 通常映射到一个 CTA |
| Warp | NVIDIA GPU 组织和调度线程的单位 | 每组 32 个线程 |
| SM | GPU 上的物理计算单元 | 为驻留的线程块提供调度、寄存器、共享内存和计算资源 |

**Warp 在哪里？** Triton 让你直接表达整块数据的计算，GPU 依旧按 Warp 组织线程。一个 SM 可以同时驻留多个线程块，具体数量受寄存器、共享内存、线程数等资源限制。Grid 的总线程数不能用来推算某一时刻同时执行的线程数。

以普通 NVIDIA 单 CTA Kernel 为例，`N = 4096`、`BLOCK_SIZE = 1024`、`num_warps = 4`。

| Program ID | 负责的元素索引 | 逻辑元素数 |
|---:|---|---:|
| 0 | 0～1023 | 1024 |
| 1 | 1024～2047 | 1024 |
| 2 | 2048～3071 | 1024 |
| 3 | 3072～4095 | 1024 |

每个 Program 使用 `4 × 32 = 128` 个线程，平均分担 `1024 ÷ 128 = 8` 个元素。这个平均数无法告诉你某个线程具体拿到哪 8 个元素，也不保证它们连续。

**改变一个参数，看看另一个量是否变化。**

| `BLOCK_SIZE` | `num_warps` | Program 数 | 每个 Program 的线程数 | 平均每线程元素数 |
|---:|---:|---:|---:|---:|
| 512 | 4 | 8 | 128 | 4 |
| 1024 | 4 | 4 | 128 | 8 |
| 1024 | 8 | 4 | 256 | 4 |

在这个一维划分中，调大 `BLOCK_SIZE` 会减少 Program 数。单独调大 `num_warps` 会改变参与每个 Program 的线程数，Grid 大小保持不变。

## 2. 用 10 个元素走完一次读写

### 2.1 用 tl.arange 生成索引

`tl.arange(0, 4)` 表示左闭右开的逻辑序列 `[0, 1, 2, 3]`。它在 Kernel 内生成索引，无需先用 PyTorch 在全局显存中单独创建一个索引 Tensor。入门时采用 `tl.arange(0, BLOCK_SIZE)`，并让 `BLOCK_SIZE` 是编译期已知的 2 的幂。

设 `N = 10`、`BLOCK_SIZE = 4`。启动 `ceil(10 / 4) = 3` 个 Program。每个 Program 都先生成相同的局部索引，再加上各自的起始偏移。

| `pid` | `pid * BLOCK_SIZE` | `offsets` | `offsets < N` |
|---:|---:|---|---|
| 0 | 0 | [0, 1, 2, 3] | [真, 真, 真, 真] |
| 1 | 4 | [4, 5, 6, 7] | [真, 真, 真, 真] |
| 2 | 8 | [8, 9, 10, 11] | [真, 真, 假, 假] |

这个例子故意用很小的块，方便手算。实际向量加法实验会用 1024 个位置。

### 2.2 指针、读取和写回

假设 `X` 指向 FP32 数组起点，起始字节地址为 1000。每个元素占 4 字节，`X + 1` 对应地址 1004，`X + 8` 对应地址 1032。指针加法按**元素**计数，表达式里无需再乘 4。

假设 `x[8:10] = [90, 100]`，`y[8:10] = [9, 10]`，用最后一个 Program 逐位置跟踪。

| 操作 | 位置 8 | 位置 9 | 位置 10 | 位置 11 |
|---|---:|---:|---:|---:|
| `mask` | 真 | 真 | 假 | 假 |
| `tl.load(X + offsets, mask=mask, other=0)` | 90 | 100 | 0 | 0 |
| `tl.load(Y + offsets, mask=mask, other=0)` | 9 | 10 | 0 | 0 |
| `x + y` | 99 | 110 | 0 | 0 |
| `tl.store(Z + offsets, x + y, mask=mask)` | 写入 99 | 写入 110 | 跳过 | 跳过 |

这里有三件事容易混淆。

1. **计算 Mask** 只生成布尔张量。真正的内存操作要显式使用它。
2. **读取时**，无效位置不读对应地址，`other` 决定返回什么值。省略 `other` 时，不能依赖无效位置的值。先执行越界的 `tl.load` 再用 `tl.where` 选结果，无法保护那次读取。
3. **写回时**，无效位置完全跳过。即使算出来的值是 0，也不能写到越界位置。

输入和输出通常位于 GPU 全局显存。`tl.load` 可能命中缓存，中间值通常分散在线程寄存器中，跨线程协作时编译器可能使用共享内存。仅凭源码中一次 `tl.load` 无法确定 HBM 实际读取了多少字节。

### 2.3 other 怎么选

把填充值也当成后续计算的一员，问自己“它会改变正确答案吗？”

| 下一步操作 | 常用填充值 | 为什么 |
|---|---|---|
| 求和 | `0.0` | 加上 0，结果不变 |
| 连乘 | `1.0` | 乘以 1，结果不变 |
| 浮点最大值 | `-float("inf")` | 无效位置不会大于有限输入 |
| 浮点最小值 | `float("inf")` | 无效位置不会小于有限输入 |
| 对有限输入做 Softmax | `-float("inf")` | 不影响最大值，取指数后贡献为 0 |

例如给 `[-5, -2, -9]` 补一个 0，最大值就会从 -2 错变成 0。求平均数时，即使补零保证了总和正确，分母仍应使用真实有效元素数。

在 Attention 中还会看到 `q_pos[:, None] >= k_pos[None, :]`。它表达每个 Query 能看到哪些 Key。这个因果条件决定哪些分数参与 Softmax，边界条件则决定哪些地址可以安全读写，读代码时应分别核对。

## 3. Reduction 与 axis

### 3.1 多个元素如何合并

Reduction（归约）把一组数据合并成更少的结果。以 8 个数求和为例，同一轮中各组加法可以并行执行。

| 阶段 | 剩余数据 | 本轮加法次数 |
|---|---|---:|
| 输入 | 1，2，3，4，5，6，7，8 | 0 |
| 第一轮 | 3，7，11，15 | 4 |
| 第二轮 | 10，26 | 2 |
| 第三轮 | 36 | 1 |

一共仍要 7 次加法，理想的树形归约只需要 3 轮依赖。对于 1024 个输入，总工作量为 1023 次加法，理想依赖深度为 10。真实 GPU 还需要考虑局部累加、Warp 内交换、跨 Warp 通信和同步。

在 Triton 中可以用 `tl.sum(x, axis=0)` 表达求和，让编译器选择实现。类似操作还有 `tl.max`、`tl.min`、`tl.argmax`、`tl.argmin` 和自定义的 `tl.reduce`。

### 3.2 为什么 PyTorch 写 dim=1，Triton 却写 axis=0

考虑矩阵 `[[1, 2, 3, 4], [5, 6, 7, 8]]`。归约时先看传入操作的**当前张量形状**。

| 当前张量 | 操作 | 输出 |
|---|---|---|
| 整个矩阵，形状 `(2, 4)` | 沿第 0 维合并两行 | `[6, 8, 10, 12]` |
| 整个矩阵，形状 `(2, 4)` | 沿第 1 维合并四列 | `[10, 26]` |
| Program 0 只加载第一行，形状 `(4,)` | `tl.sum(values, axis=0)` | `10` |
| Program 1 只加载第二行，形状 `(4,)` | `tl.sum(values, axis=0)` | `26` |

PyTorch 的 `x.sum(dim=1)` 从完整矩阵出发。每个 Triton Program 已经通过 `row = tl.program_id(0)` 选好一行，加载后是一个一维向量，它唯一的轴就是 0。

### 3.3 归约范围到哪里结束

`tl.sum` 的输入是当前 Program 手里的逻辑张量。假设 4096 个数分给 4 个 Program，每个求一次和，就得到 4 个部分和。要得到全局的一个结果，常见方法有两种。

- **分阶段归约**。各 Program 写入各自的部分和，再由后续 Kernel 继续合并。
- **原子累加**。先将输出初始化为 0，再由各 Program 用 `tl.atomic_add` 累加部分和。多个 Program 竞争同一地址可能降低性能，浮点加法顺序也可能变化。

逐行求和的每个输出只依赖一行。把完整一行交给一个 Program，就能独立得到最终结果，无需跨 Program 合并。

## 4. Triton 如何接入 PyTorch

### 4.1 分清 Host 与 Device

| 位置 | 写什么 | 例子 |
|---|---|---|
| Host，普通 Python 函数 | 检查输入、分配输出、确定 Grid、发射 Kernel | `z = torch.empty_like(x)` |
| Device，`@triton.jit` 函数 | 计算索引、加载、计算、写回 | `tl.store(Z + offsets, z, mask=mask)` |

调用 `add_kernel[grid](x, y, z, n, BLOCK_SIZE=1024, num_warps=4)` 时，启动器把 PyTorch Tensor 的数据指针交给 Kernel。输入不需要先复制到 CPU，Kernel 写入的就是 `z` 所占用的 GPU 存储。形状与步长等信息要按需显式传入。

- `@triton.jit` 表示即时编译。首次调用某个特化版本时需要编译，后续通常可复用缓存。测量稳态性能时应先预热。
- `BLOCK_SIZE: tl.constexpr` 表示该参数在编译期已知，编译器据此确定索引张量形状。修改它通常会产生新的特化版本。
- `n` 可作为运行时参数，决定哪些位置有效。
- `grid = (triton.cdiv(n, block_size),)` 用向上取整除法覆盖全部元素。末尾逗号构造一维元组。
- `grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)` 适合让 Grid 随块大小自动变化。
- `tl.program_id(0)` 取第 0 维的当前编号，`tl.num_programs(0)` 取该维的实例总数。多维 Grid 可使用 1、2 访问另外两个维度。

### 4.2 用 Stride 理解转置

一个连续的 `(3, 4)` 矩阵按行存放数据 0～11，`x.stride() = (4, 1)`。转置后 `y = x.T` 的形状是 `(4, 3)`，步长是 `(1, 4)`。每沿某个维度前进一步，步长告诉我们要在存储中移动几个元素。

```python
ptr = X + row * stride_0 + col * stride_1
```

| 逻辑位置 | 偏移计算 | 对应底层元素 |
|---|---|---:|
| `x[1, 2]` | `1 * 4 + 2 * 1` | 6 |
| `y[2, 1]` | `2 * 1 + 1 * 4` | 6 |

两个表达式访问同一块存储中的同一个元素。对转置视图生搬硬套 `row * N_COLS + col` 可能仍在合法范围内，却读到了错误位置。因此，实验二专门用转置矩阵测试步长。

### 4.3 准备实验环境

在实验室 NVIDIA GPU 服务器的 `infraLearning` 环境中检查现有安装。

```bash
conda activate infraLearning
nvidia-smi
python -c "import torch, triton; print('PyTorch', torch.__version__, 'Triton', triton.__version__); print('CUDA available', torch.cuda.is_available())"
```

以下四个完整脚本分别保存到同一个目录。示例以当前 CUDA 设备上的 FP32 输入为主，逐行计算的例子使用长度适中的非空行。示例关注前向计算，性能数据留给本机实测。

## 5. 实验一 · Vector Add

**目标**　独立写出从 `pid` 到 `tl.store` 的完整流程。保存为 `vector_add.py`。

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(X, Y, Z, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(X + offsets, mask=mask, other=0.0)
    y = tl.load(Y + offsets, mask=mask, other=0.0)
    tl.store(Z + offsets, x + y, mask=mask)


def vector_add(x, y):
    assert x.is_cuda and x.device == y.device
    assert x.shape == y.shape and x.dtype == y.dtype == torch.float32
    assert x.is_contiguous() and y.is_contiguous()
    z = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return z

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    with torch.cuda.device(x.device):
        add_kernel[grid](x, y, z, n, BLOCK_SIZE=block_size, num_warps=4)
    return z


if __name__ == "__main__":
    torch.manual_seed(8)
    for n in [0, 1, 10, 1023, 1024, 1025, 100003]:
        x = torch.randn(n, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        torch.testing.assert_close(vector_add(x, y), x + y)
        print(f"Vector Add passed, n={n}")
```

运行 `python vector_add.py`。观察 1023、1024 和 1025 三种长度。1025 比 1024 只多一个元素，却需要再启动一个 Program。

**手算大样本**　当 `n = 100003`，共需 98 个 Program。最后一个的 ID 为 97，从 `97 × 1024 = 99328` 开始，剩余 `100003 - 99328 = 675` 个有效元素，屏蔽 `1024 - 675 = 349` 个位置。

### 补充 · 需要反向传播时怎么办

直接写入输出的 Triton 前向 Kernel 不会自动为内部数学运算建立 PyTorch 求导图。对于同形状加法，输出对两个输入的局部导数都为 1。可以把以下片段放在 `vector_add.py` 末尾，显式定义反向传播。

```python
class TritonAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return vector_add(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, grad_output


if __name__ == "__main__":
    x = torch.randn(1024, device="cuda", requires_grad=True)
    y = torch.randn(1024, device="cuda", requires_grad=True)
    TritonAdd.apply(x, y).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(y.grad, torch.ones_like(y))
```

## 6. 实验二 · Row Sum

**目标**　让一个 Program 负责一行，支持连续矩阵和转置视图。保存为 `row_sum.py`。

```python
import torch
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(X, Y, n_cols, stride_0, stride_1,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    ptrs = X + row * stride_0 + cols * stride_1
    values = tl.load(ptrs, mask=cols < n_cols, other=0.0).to(tl.float32)
    total = tl.sum(values, axis=0)
    tl.store(Y + row, total)


def row_sum(x):
    assert x.is_cuda and x.ndim == 2 and x.dtype == torch.float32
    m, n = x.shape
    assert m > 0 and n > 0
    y = torch.empty(m, device=x.device, dtype=torch.float32)
    block_size = triton.next_power_of_2(n)
    with torch.cuda.device(x.device):
        row_sum_kernel[(m,)](
            x, y, n, x.stride(0), x.stride(1),
            BLOCK_SIZE=block_size, num_warps=4
        )
    return y


if __name__ == "__main__":
    torch.manual_seed(8)
    small = torch.arange(1, 13, device="cuda", dtype=torch.float32).view(3, 4)
    large = torch.randn(1024, 1000, device="cuda", dtype=torch.float32)
    for x in [small, small.T, large, large.T]:
        result = row_sum(x)
        torch.testing.assert_close(result, x.sum(dim=1), atol=1e-4, rtol=1e-4)
        print("Row Sum passed", x.shape, x.stride(), result[:4].tolist())
```

运行 `python row_sum.py`。小矩阵的预期结果是 `[10, 26, 42]`，转置后是 `[15, 18, 21, 24]`。先用这两组数检查地址，再看大矩阵的误差。

- `triton.next_power_of_2(1000)` 返回 1024，多出的 24 个位置填 0。`next_power_of_2(1024)` 仍是 1024。
- Grid 精确发射 `m` 个 Program，行号均合法，每行只写一个结果。因此输出端无需再使用列 Mask。
- 浮点加法的舍入与顺序有关。PyTorch 和 Triton 的归约顺序可能不同，所以示例使用绝对和相对误差容限。
- 单行特别长时，一个 Program 处理整行会增加资源压力。可以分段计算部分和，再进行第二阶段归约。

## 7. 实验三 · Fused Softmax

**目标**　把两次归约和逐元素运算融合到一个 Kernel。保存为 `softmax.py`。

### 7.1 先手算一行

对有限输入，先取行最大值 $m=\max_j x_j$，再计算

$$
p_i=\frac{\exp(x_i-m)}{\sum_j \exp(x_j-m)}.
$$

分子分母同时乘以相同的因子，结果不变。减去最大值后，最大的指数输入为 0，有助于避免正向溢出。

| 阶段 | 第 0 列 | 第 1 列 | 第 2 列 | 补齐位置 |
|---|---:|---:|---:|---:|
| 加载 | 1 | 2 | 3 | −∞ |
| 减去最大值 3 | −2 | −1 | 0 | −∞ |
| 取指数 | 0.1353 | 0.3679 | 1 | 0 |
| 除以行和，约 1.5032 | 0.0900 | 0.2447 | 0.6652 | 不写回 |

如果补 0，减去最大值后该位置变成 −3，给分母额外贡献约 0.0498。即使最后不写这一列，前三个概率也已经错了。**写回 Mask 无法修复先前归约时混入的错误值。**

### 7.2 完整代码

```python
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + cols
    mask = cols < n_cols
    x = tl.load(X + offsets, mask=mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=0)
    numerator = tl.exp(x - row_max)
    denominator = tl.sum(numerator, axis=0)
    tl.store(Y + offsets, numerator / denominator, mask=mask)


def softmax(x):
    assert x.is_cuda and x.ndim == 2 and x.dtype == torch.float32
    assert x.is_contiguous()
    m, n = x.shape
    assert m > 0 and n > 0
    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        softmax_kernel[(m,)](
            x, y, n, BLOCK_SIZE=triton.next_power_of_2(n), num_warps=4
        )
    return y


if __name__ == "__main__":
    torch.manual_seed(8)
    small = torch.tensor([[1., 2., 3.], [-5., -2., -9.],
                          [1000., 1001., 1002.]], device="cuda")
    large = torch.randn(1024, 1000, device="cuda", dtype=torch.float32)
    for x in [small, large]:
        y = softmax(x)
        torch.testing.assert_close(y, torch.softmax(x, dim=1),
                                   atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(y.sum(dim=1), torch.ones_like(y[:, 0]),
                                   atol=1e-5, rtol=1e-4)
        print("Softmax passed", x.shape, y[0, :3].tolist())
```

运行 `python softmax.py`。第一行和第三行相差同一个常量，Softmax 结果应近似相同。示例假设输入为有限数值、每行非空且数据连续。如果将它扩展到 Attention，整行都被屏蔽时会出现 `-inf - (-inf)`，需要根据算子定义单独处理。

### 7.3 融合节省了什么

如果用 PyTorch eager 分开写最大值、减法、指数、求和和除法，通常会发射多个 Kernel，并在操作之间读写中间张量。融合后，当前 Program 可以直接复用已加载的行数据，减少中间结果的显存往返和 Kernel 启动开销。

这里的比较对象是手动拆开的操作序列。`torch.softmax` 本身已有优化，想判断哪个更快，需要在相同输入、设备和精度下测量。

## 8. 性能实验 · 比较有效内存带宽

GPU Kernel 通常异步发射。直接在 Python 中用两次 `time.time()` 相减，可能只测到提交工作的耗时。这里先预热，再用 `triton.testing.do_bench` 统计中位耗时。两个实现共用预分配输出，避免把分配开销只算在其中一方。

FP32 向量加法每个元素读两个 4 字节输入，写一个 4 字节输出，只需要一次浮点加法。因此，算术强度约为 `1 / 12 = 0.0833 FLOP/Byte`。当数据量足够大时，通常主要受内存带宽限制。

$$
\text{有效带宽 (GB/s)}=\frac{3 \times N \times \text{每元素字节数}}{t_{\mathrm{ms}}\times 10^6}
$$

例如 `N = 2**24`，有效读写量为 192 MiB。**假设**耗时 0.2 ms，则有效带宽约为 1006.63 GB/s。这是换算示例。缓存命中等因素会使实际 HBM 流量与公式中的有效读写量不同。

### 8.1 测试脚本

保存为 `benchmark.py`，与实验一的 `vector_add.py` 放在同一目录。

```python
import torch
import triton
import triton.testing
from vector_add import add_kernel


def benchmark(n):
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn_like(x)
    z = torch.empty_like(x)
    ref = x + y
    total_bytes = 3 * n * x.element_size()

    def measure(name, run):
        z.fill_(float("nan"))
        run()  # 预热，首次调用时也会触发所需编译
        torch.testing.assert_close(z, ref)
        ms = triton.testing.do_bench(run, return_mode="median")
        gbps = total_bytes / (ms * 1e6)
        print(f"{name:24s} {ms:.6f} ms  {gbps:.2f} GB/s")

    measure("PyTorch", lambda: torch.add(x, y, out=z))
    for block in (256, 512, 1024, 2048):
        grid = (triton.cdiv(n, block),)
        for warps in (2, 4, 8):
            def run():
                add_kernel[grid](x, y, z, n, BLOCK_SIZE=block, num_warps=warps)

            measure(f"block={block}, warps={warps}", run)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    for n in (2**14, 2**24):
        print(f"N={n}")
        benchmark(n)
```

运行 `python benchmark.py`。每个输入规模分别测 PyTorch 和 12 种 Triton 配置。大样本需要同时保留 `x`、`y`、`z` 和 `ref` 四个 Tensor，仅这些数据就占 256 MiB，测试工具和运行时还会使用额外空间。

### 8.2 实测记录表

GPU 型号 ______　PyTorch 版本 ______　Triton 版本 ______

| N | 实现 | BLOCK_SIZE | num_warps | 中位耗时 / ms | 有效带宽 / GB/s |
|---:|---|---:|---:|---:|---:|
| 16384 | PyTorch | — | — | 待测 | 待测 |
| 16384 | Triton 最快配置 | 待测 | 待测 | 待测 | 待测 |
| 16777216 | PyTorch | — | — | 待测 | 待测 |
| 16777216 | Triton 最快配置 | 待测 | 待测 | 待测 | 待测 |

先固定 `num_warps` 比较块大小，再固定块大小比较 Warp 数。小输入可能更受启动开销影响。大块会增加每个 Program 的工作量，也可能带来更高的寄存器压力。更多 Warp 可能提高并行度，也可能限制同一个 SM 上能同时驻留的线程块数量。仅凭耗时无法确认具体瓶颈，可以在下一次 GPU 性能分析时用分析工具验证。

## 9. 复习速查

| 读代码时问自己 | 看哪些表达式 |
|---|---|
| 启动几个 Program？ | `grid`、`triton.cdiv`、`tl.num_programs` |
| 当前 Program 是谁？ | `tl.program_id(0)`，可类比常见 CUDA 写法中的 `blockIdx.x` |
| 一次处理哪些元素？ | `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` |
| 哪些位置可以访问？ | `mask = offsets < n` |
| 无效位置会不会影响归约？ | `tl.load(..., mask=mask, other=...)` 中的填充值 |
| 是按行、按列，还是对整个向量归约？ | 先看加载后的逻辑形状，再看 `axis` |
| 输出地址会不会冲突？ | `tl.store` 的指针是否由不同 Program 重复写入 |
| 输入转置后还能工作吗？ | 核对 `stride` 或连续性检查 |
| 是数据块大小还是线程数？ | `BLOCK_SIZE` 表示逻辑位置数，普通 NVIDIA 单 CTA 场景中 `num_warps × 32` 给出线程数 |

### 自测题

1. `N = 4097`，`BLOCK_SIZE = 1024`，`num_warps = 4`。需要几个 Program？最后一个有多少个有效位置？每个 Program 有多少线程？
2. 一个 Program 对 1000 个数做平均，补到 1024 后求和，最后除以多少？
3. 为什么 Softmax 的无效位置填 0，即使所有真实输入都是正数也可能出错？
4. 4 个 Program 各自执行 `tl.sum` 后，能否直接把任意一个结果当作全局总和？
5. 矩阵转置后，为什么没有越界也可能算错？

**参考答案**

1. 共 5 个，最后一个只有 1 个有效位置，每个 Program 有 128 个线程。
2. 补零后除以 1000。只有真实元素计入分母。
3. 补零位置取指数后仍会给分母贡献正值，改变所有有效位置的概率。
4. 不能。每个结果只覆盖本 Program 的输入，需继续归约或原子累加。
5. 转置改变了逻辑维度与存储地址的对应关系，忽略步长可能读到合法地址上的另一个元素。

### 5 小时学习清单

- [ ] 45 分钟　画出 Program、数据块、CTA、Warp 和 SM 的关系。
- [ ] 45 分钟　遮住第 2 节的表格，手算 10 个元素的索引、Mask 和写回结果。
- [ ] 45 分钟　独立实现 Vector Add，测试整块和多出一个元素的情况。
- [ ] 45 分钟　实现 Row Sum，用转置矩阵验证 Stride。
- [ ] 45 分钟　实现 Fused Softmax，验证概率之和与数值稳定性。
- [ ] 30 分钟　运行带宽测试，记录两种输入规模下的最佳配置。
- [ ] 45 分钟　完成自测，对照官方教程复盘。

### 延伸阅读

1. [Vector Addition 官方教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)　对照实验一，关注 Grid、全局偏移与边界保护。
2. [Triton Language API](https://triton-lang.org/main/python-api/triton.language.html)　查阅 `arange`、`load`、`store` 和归约函数的参数。
3. [Fused Softmax 官方教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)　对照实验三，重点分析融合前后的中间张量读写。
4. [Triton 教程源码](https://github.com/triton-lang/triton/tree/main/python/tutorials)　先读向量加法和 Softmax，再尝试矩阵乘法。

> **一句话复习**　Program 决定谁来算，索引决定算哪些数据，Mask 决定哪些地址可访问，填充值决定无效位置如何参与后续计算，归约轴和写回地址共同决定输出形状。
