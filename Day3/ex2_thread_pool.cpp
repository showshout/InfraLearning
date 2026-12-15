
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <vector>
#include <functional>
#include <chrono>
#include <stdexcept>
#include <utility>

using namespace std;

class ThreadPool {
private:
    // 工作线程
    vector<thread> workers;

    // 任务队列
    queue<function<void()>> tasks;

    // 同步机制
    mutex mtx;
    condition_variable cv;

    // 停止标志
    bool stop = false;

    // 工作线程执行的函数
    void worker() {
        while (true) {
            function<void()> task;

            {
                unique_lock<mutex> lock(mtx);

                // 没有任务时阻塞等待
                cv.wait(lock, [this]() {
                    return stop || !tasks.empty();
                });

                // 线程池关闭且任务全部执行完毕
                if (stop && tasks.empty()) {
                    return;
                }

                // 取出队首任务
                task = move(tasks.front());
                tasks.pop();
            }

            // 注意：在锁的作用域之外执行任务
            try {
                task();
            } catch (const exception& e) {
                cerr << "Task error: "
                     << e.what() << endl;
            } catch (...) {
                cerr << "Unknown task error" << endl;
            }
        }
    }

    // 关闭线程池并回收线程
    void shutdown() {
        {
            lock_guard<mutex> lock(mtx);
            stop = true;
        }

        // 唤醒所有工作线程
        cv.notify_all();

        // 等待所有线程结束
        for (auto& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

public:
    // 构造函数：创建指定数量的工作线程
    explicit ThreadPool(size_t num_threads) {
        if (num_threads == 0) {
            throw invalid_argument(
                "Thread count must be positive"
            );
        }

        try {
            for (size_t i = 0; i < num_threads; i++) {
                workers.emplace_back([this]() {
                    worker();
                });
            }
        } catch (...) {
            // 如果部分线程创建失败，回收已创建的线程
            shutdown();
            throw;
        }
    }

    // 禁止拷贝
    ThreadPool(const ThreadPool&) = delete;

    ThreadPool& operator=(const ThreadPool&) = delete;

    // 提交任务
    void submit(function<void()> task) {
        {
            lock_guard<mutex> lock(mtx);

            if (stop) {
                throw runtime_error(
                    "ThreadPool has stopped"
                );
            }

            tasks.push(move(task));
        }

        // 唤醒一个工作线程
        cv.notify_one();
    }

    // 析构函数
    ~ThreadPool() {
        shutdown();
    }
};

mutex print_mtx;

int main() {
    {
        // 创建包含4个工作线程的线程池
        ThreadPool pool(4);

        // 提交10个任务
        for (int i = 0; i < 10; i++) {
            pool.submit([i]() {
                {
                    lock_guard<mutex> lock(print_mtx);

                    cout << "Task " << i
                         << " starts, thread ID: "
                         << this_thread::get_id()
                         << endl;
                }

                // 模拟耗时任务
                this_thread::sleep_for(
                    chrono::milliseconds(1000)
                );

                {
                    lock_guard<mutex> lock(print_mtx);

                    cout << "Task " << i
                         << " finished" << endl;
                }
            });
        }

        // 离开作用域，自动析构线程池
        // 等待所有任务执行完成
    }

    cout << "All tasks finished!" << endl;

    return 0;
}
