#include <iostream>
#include <vector>
#include <cstddef>
#include <stdexcept>

using namespace std;

class MemoryPool {
private:
    vector<float> pool_;          // 底层连续内存
    size_t block_size_;           // 每个块包含的元素数量
    size_t block_count_;          // 内存块总数量

    vector<float*> free_list_;    // 空闲内存块列表

public:
    // 构造函数：预分配内存
    MemoryPool(size_t block_size, size_t block_count)
        : block_size_(block_size),
          block_count_(block_count) {

        if (block_size == 0 || block_count == 0 ||
            block_count > pool_.max_size() / block_size) {
            throw invalid_argument("Invalid pool size");
        }

        pool_.resize(block_size_ * block_count_);

        free_list_.reserve(block_count_);

        // 将大块内存划分为多个小块
        for (size_t i = 0; i < block_count_; i++) {
            float* block = pool_.data() + i * block_size_;

            free_list_.push_back(block);
        }

        cout << "Memory pool initialized" << endl;
        cout << "Total blocks: " << block_count_ << endl;
        cout << "Block size: "
             << block_size_ * sizeof(float)
             << " bytes" << endl;
    }

    // 析构函数：vector 自动释放底层内存
    ~MemoryPool() {
        cout << "Memory pool destroyed" << endl;
    }

    // 禁止拷贝
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // 禁止移动
    MemoryPool(MemoryPool&&) = delete;
    MemoryPool& operator=(MemoryPool&&) = delete;

    // 分配一个内存块
    float* allocate() {
        if (free_list_.empty()) {
            throw bad_alloc();
        }

        float* block = free_list_.back();

        free_list_.pop_back();

        return block;
    }

    // 回收一个内存块
    // 调用者必须保证 block 来自本池且尚未归还
    void deallocate(float* block) {
        if (block == nullptr) {
            return;
        }

        free_list_.push_back(block);
    }

    // 获取空闲块数量
    size_t available() const {
        return free_list_.size();
    }

    // 获取使用中的块数量
    size_t used() const {
        return block_count_ - free_list_.size();
    }

    // 获取总容量（块数）
    size_t capacity() const {
        return block_count_;
    }

    // 打印内存池状态
    void print_status() const {
        cout << "Total: " << capacity()
             << ", Used: " << used()
             << ", Free: " << available()
             << endl;
    }
};

int main() {
    // 每个块包含1024个float，共4个块
    MemoryPool pool(1024, 4);

    pool.print_status();

    // 分配两个内存块
    float* a = pool.allocate();
    float* b = pool.allocate();

    a[0] = 10.0f;
    b[0] = 20.0f;

    cout << "a address: " << a << endl;
    cout << "b address: " << b << endl;

    pool.print_status();

    // 归还a
    pool.deallocate(a);

    pool.print_status();

    // 再次申请
    float* c = pool.allocate();

    cout << "c address: " << c << endl;
    cout << "c[0]: " << c[0] << endl;

    pool.print_status();

    // 归还剩余内存
    pool.deallocate(b);
    pool.deallocate(c);

    pool.print_status();

    return 0;
}