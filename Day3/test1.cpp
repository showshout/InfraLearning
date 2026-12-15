#include <iostream>
#include <unistd.h>
#include <sys/wait.h>

using namespace std;

int main() {
    int value = 100;
    cout<<"打印一下1"<<endl;
    pid_t pid = fork();
    pid_t pid2 = fork();
    if (pid < 0) {
        return 1;
    }
    cout<<"打印一下2"<<endl;
    value = 200;
    if (pid == 0) {
        
        value++;
        cout << "Child PID: " << getpid()
             << ", value: " << value << endl;
    } else {
        waitpid(pid, nullptr, 0);

        cout << "Parent PID: " << getpid()
             << ", value: " << value << endl;
    }

    return 0;
}