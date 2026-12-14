#include <iostream>
#include <memory>
#include <cstddef>

class Buffer {
private:
    std::unique_ptr<float[]> data_;
    std::size_t size_;

public:
    explicit Buffer(std::size_t size)
        : data_(std::make_unique<float[]>(size)),
          size_(size) {}

    float* data() {
        return data_.get();
    }

    float& operator[](std::size_t index) {
        return data_[index];
    }

    std::size_t size() const {
        return size_;
    }
};

int main() {
    Buffer buffer(1024);

    buffer[0] = 100.0f;

    std::cout << buffer[0] << "\n";

    std::cout <<buffer.data()<< "\n";
}