#include <pybind11/pybind11.h>
#include "memory_pool.h"

namespace py = pybind11;

PYBIND11_MODULE(memory_pool_cpp, m) {

    m.doc() = "C++ Memory Pool Module";

    py::class_<MemoryPool>(m, "MemoryPool")

        // 构造函数
        .def(py::init<std::size_t, std::size_t>(),
             py::arg("block_size"),
             py::arg("block_count"))

        // 查询空闲块数量
        .def("available", &MemoryPool::available)

        // 查询使用中的块数量
        .def("used", &MemoryPool::used)

        // 查询总容量
        .def("capacity", &MemoryPool::capacity)

        // 打印内存池状态
        .def("print_status", &MemoryPool::print_status);
}