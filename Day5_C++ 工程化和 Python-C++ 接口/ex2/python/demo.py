import memory_pool_cpp

pool = memory_pool_cpp.MemoryPool(
    block_size=1024,
    block_count=4
)

print("Capacity:", pool.capacity())
print("Available:", pool.available())
print("Used:", pool.used())

pool.print_status()

assert pool.capacity() == 4
assert pool.available() == 4
assert pool.used() == 0

print("Basic test passed!")