#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstddef>
#include <new>

using namespace std;

using Clock = chrono::steady_clock;

// 防止编译器过度优化内存访问
volatile float sink = 0;

// ===============================
// 1. 内存池实现
// ===============================

class MemoryPool {
private:
    vector<float> pool_;
    vector<float*> free_list_;

    size_t block_size_;
    size_t block_count_;

public:
    MemoryPool(size_t block_size, size_t block_count)
        : block_size_(block_size),
          block_count_(block_count) {

        // 预分配连续内存
        pool_.resize(block_size_ * block_count_);

        // 预分配空闲列表空间
        free_list_.reserve(block_count_);

        // 划分内存块
        for (size_t i = 0; i < block_count_; ++i) {
            free_list_.push_back(
                pool_.data() + i * block_size_
            );
        }
    }

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // 分配内存块
    float* allocate() {
        if (free_list_.empty()) {
            throw bad_alloc();
        }

        float* ptr = free_list_.back();
        free_list_.pop_back();

        return ptr;
    }

    // 归还内存块
    void deallocate(float* ptr) {
        free_list_.push_back(ptr);
    }
};

// ===============================
// 2. 模拟实际的数据访问
// ===============================

// GCC / Clang：禁止内联，减少基准测试被优化的可能
__attribute__((noinline))
void process(float* data, size_t i) {
    data[0] = static_cast<float>(i);
    data[1] = data[0] + 1.0f;

    sink = data[1];
}

// ===============================
// 3. 测试普通 new/delete
// ===============================

double benchmark_new_delete(size_t iterations,
                            size_t block_size) {

    auto start = Clock::now();

    for (size_t i = 0; i < iterations; ++i) {

        // 申请内存
        float* ptr = new float[block_size];

        // 模拟数据处理
        process(ptr, i);

        // 释放内存
        delete[] ptr;
    }

    auto end = Clock::now();

    return chrono::duration<double, milli>(
        end - start
    ).count();
}

// ===============================
// 4. 测试内存池
// ===============================

double benchmark_memory_pool(MemoryPool& pool,
                             size_t iterations) {

    auto start = Clock::now();

    for (size_t i = 0; i < iterations; ++i) {

        // 从内存池申请
        float* ptr = pool.allocate();

        // 模拟相同的数据处理
        process(ptr, i);

        // 归还内存池
        pool.deallocate(ptr);
    }

    auto end = Clock::now();

    return chrono::duration<double, milli>(
        end - start
    ).count();
}

// ===============================
// 5. 主函数
// ===============================

int main() {

    constexpr size_t ITERATIONS = 10000000;
    constexpr size_t BLOCK_SIZE = 1024;
    constexpr size_t BLOCK_COUNT = 128;
    constexpr size_t WARMUP = 100000;

    cout << fixed << setprecision(4);

    cout << "Iterations: " << ITERATIONS << endl;

    cout << "Block size: "
         << BLOCK_SIZE * sizeof(float)
         << " bytes" << endl;

    cout << "Block count: "
         << BLOCK_COUNT << endl;

    cout << "Pool capacity: "
         << BLOCK_SIZE * BLOCK_COUNT * sizeof(float)
         / 1024.0
         << " KB" << endl;

    // 单独统计内存池初始化耗时
    auto init_start = Clock::now();

    MemoryPool pool(BLOCK_SIZE, BLOCK_COUNT);

    auto init_end = Clock::now();

    double init_time =
        chrono::duration<double, milli>(
            init_end - init_start
        ).count();

    // 预热，减少首次运行的影响
    benchmark_new_delete(WARMUP, BLOCK_SIZE);
    benchmark_memory_pool(pool, WARMUP);

    // 正式测试
    double normal_time =
        benchmark_new_delete(ITERATIONS, BLOCK_SIZE);

    double pool_time =
        benchmark_memory_pool(pool, ITERATIONS);

    cout << "\n========== Result ==========\n";

    cout << "Pool initialization: "
         << init_time << " ms" << endl;

    cout << "new/delete: "
         << normal_time << " ms" << endl;

    cout << "Memory Pool: "
         << pool_time << " ms" << endl;

    cout << "Memory Pool + initialization: "
         << pool_time + init_time << " ms" << endl;

    cout << "Speedup: "
         << normal_time / pool_time
         << "x" << endl;

    cout << "Time reduction: "
         << (1.0 - pool_time / normal_time) * 100
         << "%" << endl;

    cout << "\nAverage new/delete: "
         << normal_time * 1e6 / ITERATIONS
         << " ns/op" << endl;

    cout << "Average Memory Pool: "
         << pool_time * 1e6 / ITERATIONS
         << " ns/op" << endl;

    return 0;
}