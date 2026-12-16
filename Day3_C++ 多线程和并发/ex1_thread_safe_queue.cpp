
#include <iostream>
#include <queue>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <chrono>
#include <utility>
#include <functional>

using namespace std;

template<typename T>
class ThreadSafeQueue {
private:
    queue<T> q;

    mutable mutex mtx;

    condition_variable cv;

    bool closed = false;

public:
    ThreadSafeQueue() = default;

    // 禁止拷贝
    ThreadSafeQueue(const ThreadSafeQueue&) = delete;

    ThreadSafeQueue& operator=(
        const ThreadSafeQueue&) = delete;

    // 入队
    bool push(T value) {
        {
            lock_guard<mutex> lock(mtx);

            if (closed) {
                return false;
            }

            q.push(move(value));
        }

        // 唤醒一个等待中的消费者
        cv.notify_one();

        return true;
    }

    // 阻塞式出队
    bool pop(T& value) {
        unique_lock<mutex> lock(mtx);

        // 队列为空且未关闭时，阻塞等待
        cv.wait(lock, [this]() {
            return !q.empty() || closed;
        });

        // 队列已关闭且没有剩余元素
        if (q.empty()) {
            return false;
        }

        value = move(q.front());
        q.pop();

        return true;
    }

    // 非阻塞式出队
    bool try_pop(T& value) {
        lock_guard<mutex> lock(mtx);

        if (q.empty()) {
            return false;
        }

        value = move(q.front());
        q.pop();

        return true;
    }

    // 判断队列是否为空
    bool empty() const {
        lock_guard<mutex> lock(mtx);

        return q.empty();
    }

    // 获取队列大小
    size_t size() const {
        lock_guard<mutex> lock(mtx);

        return q.size();
    }

    // 关闭队列
    void close() {
        {
            lock_guard<mutex> lock(mtx);
            closed = true;
        }

        // 唤醒所有等待中的消费者
        cv.notify_all();
    }
};


// 用于保护控制台输出
mutex print_mtx;


// 生产者线程
void producer(ThreadSafeQueue<int>& q, int id) {
    for (int i = 0; i < 5; i++) {
        int value = id * 100 + i;

        if (!q.push(value)) {
            break;
        }

        {
            lock_guard<mutex> lock(print_mtx);

            cout << "Producer " << id
                 << " push: " << value << endl;
        }

        this_thread::sleep_for(
            chrono::milliseconds(100)
        );
    }
}


// 消费者线程
void consumer(ThreadSafeQueue<int>& q, int id) {
    int value;

    while (q.pop(value)) {
        {
            lock_guard<mutex> lock(print_mtx);

            cout << "Consumer " << id
                 << " pop: " << value << endl;
        }

        // 模拟任务处理
        this_thread::sleep_for(
            chrono::milliseconds(200)
        );
    }

    {
        lock_guard<mutex> lock(print_mtx);

        cout << "Consumer " << id
             << " finished" << endl;
    }
}


int main() {
    ThreadSafeQueue<int> q;

    // 创建两个生产者
    thread p1(producer, ref(q), 1);
    thread p2(producer, ref(q), 2);

    // 创建两个消费者
    thread c1(consumer, ref(q), 1);
    thread c2(consumer, ref(q), 2);

    // 等待生产者完成
    p1.join();
    p2.join();

    // 关闭队列
    q.close();

    // 等待消费者处理完剩余任务
    c1.join();
    c2.join();

    cout << "Remaining tasks: "
         << q.size() << endl;

    cout << "All tasks finished" << endl;

    return 0;
}
