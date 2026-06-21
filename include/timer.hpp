#pragma once
#include <chrono>

struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point t0;

    void start() { t0 = Clock::now(); }

    double stop() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};
