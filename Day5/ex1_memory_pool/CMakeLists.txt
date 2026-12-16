cmake_minimum_required(VERSION 3.16)

project(memory_pool_lab LANGUAGES CXX)

add_library(memory_pool STATIC
    src/memory_pool.cpp
)

target_include_directories(memory_pool PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(memory_pool PUBLIC cxx_std_17)

add_executable(memory_pool_demo
    examples/main.cpp
)

target_link_libraries(memory_pool_demo PRIVATE
    memory_pool
)