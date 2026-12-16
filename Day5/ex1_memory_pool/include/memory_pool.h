#pragma once

#include <cstddef>
#include <vector>

class MemoryPool {
public:
    MemoryPool(std::size_t block_size, std::size_t block_count);
    ~MemoryPool();

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    MemoryPool(MemoryPool&&) = delete;
    MemoryPool& operator=(MemoryPool&&) = delete;

    float* allocate();
    void deallocate(float* block);

    std::size_t available() const;
    std::size_t used() const;
    std::size_t capacity() const;

    void print_status() const;

private:
    std::vector<float> pool_;
    std::size_t block_size_;
    std::size_t block_count_;
    std::vector<float*> free_list_;
};