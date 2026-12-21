cmake_minimum_required(VERSION 3.18)

project(memory_pool_lab LANGUAGES CXX)

# ==========================
# 1. 查找依赖
# ==========================

find_package(
    Python REQUIRED
    COMPONENTS Interpreter Development.Module
)

find_package(pybind11 CONFIG REQUIRED)

# ==========================
# 2. 构建 C++ 静态库
# ==========================

add_library(memory_pool STATIC
    src/memory_pool.cpp
)

target_include_directories(memory_pool PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(memory_pool PUBLIC cxx_std_17)

set_target_properties(memory_pool PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# ==========================
# 3. 构建 C++ 示例程序
# ==========================

add_executable(memory_pool_demo
    examples/main.cpp
)

target_link_libraries(memory_pool_demo PRIVATE
    memory_pool
)

# ==========================
# 4. 构建 Python 扩展模块
# ==========================

pybind11_add_module(memory_pool_cpp
    bindings/bindings.cpp
)

target_link_libraries(memory_pool_cpp PRIVATE
    memory_pool
)