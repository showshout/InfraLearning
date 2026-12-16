#include "memory_pool.h"

#include <iostream>
using namespace std;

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