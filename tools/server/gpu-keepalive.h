#pragma once
#include <atomic>
#include <thread>
class gpu_keepalive {
public:
    explicit gpu_keepalive(unsigned iterations);
    ~gpu_keepalive();
    bool ready = false;
private:
    std::atomic<bool> stopped{false};
    std::thread worker;
};
