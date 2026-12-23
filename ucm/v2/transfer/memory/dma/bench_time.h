// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <time.h>

namespace UC::BenchTime {
// Single submitter. One scope per block/phase, never one clock pair per IO.
struct Stamp {
    int64_t wall{};
    int64_t cpu{};
};
inline Stamp Now()
{
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) {
        throw std::runtime_error("CLOCK_THREAD_CPUTIME_ID unavailable");
    }
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    return {std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
            static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec};
}
struct Totals {
    Stamp h2d, d2d, events;
    std::size_t h2dCalls{}, d2dCalls{}, eventCalls{};
};
inline thread_local Totals totals;
inline thread_local bool enabled = false;
struct Scope {
    Stamp& sum;
    Stamp start{};
    Scope(Stamp& target, std::size_t& count, std::size_t calls = 1) : sum(target)
    {
        if (enabled) {
            count += calls;
            start = Now();
        }
    }
    ~Scope() noexcept(false)
    {
        if (enabled) {
            const auto end = Now();
            sum.wall += end.wall - start.wall;
            sum.cpu += end.cpu - start.cpu;
        }
    }
};
}  // namespace UC::BenchTime
