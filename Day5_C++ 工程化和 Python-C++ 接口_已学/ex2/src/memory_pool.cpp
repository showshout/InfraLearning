#include "memory_pool.h"

#include <iostream>
#include <new>
#include <stdexcept>

MemoryPool::MemoryPool(std::size_t block_size, std::size_t block_count)
    : block_size_(block_size), block_count_(block_count) {
    // 先检查大小，避免元素数量相乘时溢出。
    if (block_size == 0 || block_count == 0 ||
        block_count > pool_.max_size() / block_size) {
        throw std::invalid_argument("Invalid pool size");
    }

    pool_.resize(block_size_ * block_count_);
    free_list_.reserve(block_count_);

    // 每个块包含 block_size_ 个 float。
    for (std::size_t i = 0; i < block_count_; ++i) {
        free_list_.push_back(pool_.data() + i * block_size_);
    }

    std::cout << "Memory pool initialized" << std::endl;
    std::cout << "Total blocks: " << block_count_ << std::endl;
    std::cout << "Block size: " << block_size_ * sizeof(float)
              << " bytes" << std::endl;
}

MemoryPool::~MemoryPool() {
    // vector 成员会自动释放底层内存，无需手动 delete。
    std::cout << "Memory pool destroyed" << std::endl;
}

float* MemoryPool::allocate() {
    if (free_list_.empty()) {
        throw std::bad_alloc();
    }

    float* block = free_list_.back();
    free_list_.pop_back();
    return block;
}

void MemoryPool::deallocate(float* block) {
    if (block == nullptr) {
        return;
    }

    // 调用者必须保证 block 来自本池且尚未归还。
    free_list_.push_back(block);
}

std::size_t MemoryPool::available() const {
    return free_list_.size();
}

std::size_t MemoryPool::used() const {
    return block_count_ - free_list_.size();
}

std::size_t MemoryPool::capacity() const {
    return block_count_;
}

void MemoryPool::print_status() const {
    std::cout << "Total: " << capacity()
              << ", Used: " << used()
              << ", Free: " << available() << std::endl;
}
