// Standalone GLM-5.3 scatter experiment. See run_glm53_scatter.py.
// Same lane order, staging dependencies and terminal waits as StagedH2D in
// bench_ascend_dma.cc. The shared library needs only CANN and C++17.
#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
constexpr int kLanes = 4;
constexpr int kIO = 120;
constexpr size_t kPayload = 6904320;
constexpr size_t kStride = 6905856;

// The Python caller owns the four kernel streams and the uploaded address tables.
// The preparation callback runs once, outside all timed and verification rounds.
using Prepare = int (*)(const uint64_t*, const uint64_t*);
using Launch = int (*)(int);
struct Sample {
    double elapsedMs, submitMs, submitCpuMs, h2dCpuMs, scatterCpuMs, maxWorkerScatterWallMs;
    uint64_t h2dCalls, scatterCalls;
};

void Check(aclError code, const char* op)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(op) + " rc=" + std::to_string(code));
    }
}
#define ACL_CHECK(expr) Check((expr), #expr)

double Ms(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}
double CpuMs()
{
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) {
        throw std::runtime_error("thread CPU clock");
    }
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

struct Lane {
    aclrtStream copy{}, scatter{};
    void* slot[2]{};
};
struct EventPair {
    aclrtEvent ready{}, done{};
};
struct Transfer {
    uint64_t src, dst;
};
struct alignas(64) Worker {
    double cpu{}, h2d{}, scatter{}, scatterWall{};
    uint64_t copies{}, scatters{};
    std::exception_ptr error;
};

class Benchmark {
public:
    Benchmark(int blocks, int threads, bool pipeline, Launch launch)
        : blocks_(blocks),
          threads_(threads),
          pipe_(pipeline),
          launch_(launch),
          events_(blocks),
          plan_(blocks * kIO)
    {
    }
    Benchmark(const Benchmark&) = delete;
    Benchmark& operator=(const Benchmark&) = delete;

    ~Benchmark()
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        start_.notify_all();
        for (auto& worker : pool_) { worker.join(); }
        for (auto& l : lanes_) {
            if (l.copy) { aclrtSynchronizeStream(l.copy); }
            if (pipe_ && l.scatter) { aclrtSynchronizeStream(l.scatter); }
        }
        for (auto& p : events_) {
            if (p.ready) { aclrtDestroyEvent(p.ready); }
            if (p.done) { aclrtDestroyEvent(p.done); }
        }
        for (auto& l : lanes_) {
            if (l.copy && (pipe_ || !launch_)) { aclrtDestroyStream(l.copy); }
            if (pipe_ && !launch_ && l.scatter) { aclrtDestroyStream(l.scatter); }
            for (auto slot : l.slot) {
                if (slot) { aclrtFree(slot); }
            }
        }
        if (output_) { aclrtFree(output_); }
        if (host_) { aclrtFreeHost(host_); }
    }

    void Setup(const int32_t* sizes, aclrtStream* borrowed, Prepare prepare)
    {
        ACL_CHECK(aclrtGetCurrentContext(&context_));
        std::copy_n(sizes, kIO, sizes_.begin());
        size_t sum = 0;
        for (auto n : sizes_) {
            if (n <= 0) { throw std::runtime_error("bad tensor size"); }
            sum += n;
        }
        if (sum != kPayload) { throw std::runtime_error("bad block size"); }
        ACL_CHECK(aclrtMallocHost(&host_, blocks_ * kStride));
        ACL_CHECK(aclrtMalloc(&output_, blocks_ * kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
        for (int i = 0; i < kLanes; ++i) {
            auto& lane = lanes_[i];
            if (launch_) {
                lane.scatter = borrowed[i];
                if (!lane.scatter) { throw std::runtime_error("missing kernel stream"); }
            } else {
                ACL_CHECK(aclrtCreateStream(&lane.scatter));
            }
            if (pipe_) {
                ACL_CHECK(aclrtCreateStream(&lane.copy));
            } else {
                lane.copy = lane.scatter;
            }
            for (int j = 0; j < (pipe_ ? 2 : 1); ++j) {
                ACL_CHECK(aclrtMalloc(&lane.slot[j], kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }
        for (auto& p : events_) {
            ACL_CHECK(aclrtCreateEvent(&p.done));
            if (pipe_) { ACL_CHECK(aclrtCreateEvent(&p.ready)); }
        }
        for (int b = 0; b < blocks_; ++b) {
            size_t offset = 0;
            for (int i = 0; i < kIO; ++i) {
                plan_[b * kIO + i] = {
                    reinterpret_cast<uint64_t>(Slot(b)) + offset,
                    reinterpret_cast<uint64_t>(output_) + offset * blocks_ + size_t(b) * sizes_[i]};
                offset += sizes_[i];
            }
        }
        if (launch_) {
            std::vector<uint64_t> src, dst;
            for (const auto& io : plan_) {
                src.push_back(io.src);
                dst.push_back(io.dst);
            }
            if (prepare(src.data(), dst.data())) {
                throw std::runtime_error("Triton metadata setup failed");
            }
        }
        // Thread zero is the caller. Only native ACL paths have extra submitters.
        for (int i = 1; i < threads_; ++i) { pool_.emplace_back(&Benchmark::Loop, this, i); }
    }

    void Seed(uint64_t salt)
    {
        auto* data = static_cast<Byte*>(host_);
        for (size_t pos = 0; pos < blocks_ * kStride; pos += 8) {
            const uint64_t v = (pos + salt) * 0x9e3779b97f4a7c15ULL;
            std::memcpy(data + pos, &v, sizeof(v));
        }
        ACL_CHECK(aclrtMemset(output_, blocks_ * kPayload, 0xa5, blocks_ * kPayload));
    }

    void Verify()
    {
        // Independently reconstruct [io][block] in bounded host windows.
        std::vector<Byte> readback(8 << 20);
        size_t offset = 0;
        for (int i = 0; i < kIO; ++i) {
            size_t n = sizes_[i];
            int first = 0;
            while (first < blocks_) {
                int count = std::min(blocks_ - first, int(readback.size() / n));
                auto* src = static_cast<Byte*>(output_) + blocks_ * offset + first * n;
                ACL_CHECK(aclrtMemcpy(readback.data(), readback.size(), src, n * count,
                                      ACL_MEMCPY_DEVICE_TO_HOST));
                for (int j = 0; j < count; ++j) {
                    auto* expected = static_cast<Byte*>(host_) + (first + j) * kStride + offset;
                    if (std::memcmp(expected, readback.data() + j * n, n)) {
                        throw std::runtime_error("mismatch block=" + std::to_string(first + j) +
                                                 " tensor=" + std::to_string(i));
                    }
                }
                first += count;
            }
            offset += n;
        }
    }

    Sample Round(bool profile)
    {
        const auto begin = Clock::now();
        if (threads_ > 1) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                profile_ = profile;
                pending_ = threads_ - 1;
                ++generation_;
            }
            start_.notify_all();
        }
        Submit(0, profile);
        if (threads_ > 1) {
            std::unique_lock<std::mutex> lock(mu_);
            finished_.wait(lock, [&] { return pending_ == 0; });
        }
        const auto issued = Clock::now();
        for (int i = 0; i < threads_; ++i) {
            if (workers_[i].error) { std::rethrow_exception(workers_[i].error); }
        }
        for (auto& p : events_) { ACL_CHECK(aclrtSynchronizeEvent(p.done)); }
        const auto end = Clock::now();
        Sample s{};
        s.elapsedMs = Ms(begin, end);
        s.submitMs = Ms(begin, issued);
        for (int i = 0; i < threads_; ++i) {
            const auto& w = workers_[i];
            s.submitCpuMs += w.cpu;
            s.h2dCpuMs += w.h2d;
            s.scatterCpuMs += w.scatter;
            s.maxWorkerScatterWallMs = std::max(s.maxWorkerScatterWallMs, w.scatterWall);
            s.h2dCalls += w.copies;
            s.scatterCalls += w.scatters;
        }
        return s;
    }

private:
    void* Slot(int b) const { return lanes_[b % kLanes].slot[pipe_ ? ((b / kLanes) % 2) : 0]; }

    void Stage(int b, Worker& w, bool profile)
    {
        auto stream = lanes_[b % kLanes].copy;
        if (pipe_ && b >= 2 * kLanes) {
            ACL_CHECK(aclrtStreamWaitEvent(stream, events_[b - 2 * kLanes].done));
        }
        auto* src = static_cast<Byte*>(host_) + b * kStride;
        const double cpu = profile ? CpuMs() : 0;
        ACL_CHECK(
            aclrtMemcpyAsync(Slot(b), kPayload, src, kPayload, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (profile) { w.h2d += CpuMs() - cpu; }
        ++w.copies;
        if (pipe_) { ACL_CHECK(aclrtRecordEvent(events_[b].ready, stream)); }
    }

    void Scatter(int b, Worker& w, bool profile)
    {
        auto stream = lanes_[b % kLanes].scatter;
        if (pipe_) { ACL_CHECK(aclrtStreamWaitEvent(stream, events_[b].ready)); }
        const auto wall = profile ? Clock::now() : Clock::time_point{};
        const double cpu = profile ? CpuMs() : 0;
        if (launch_) {
            if (launch_(b)) { throw std::runtime_error("Triton launch failed"); }
            ++w.scatters;
        } else {
            for (int i = 0; i < kIO; ++i) {
                const auto& io = plan_[b * kIO + i];
                ACL_CHECK(aclrtMemcpyAsync(reinterpret_cast<void*>(io.dst), sizes_[i],
                                           reinterpret_cast<const void*>(io.src), sizes_[i],
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
            }
            w.scatters += kIO;
        }
        if (profile) {
            w.scatter += CpuMs() - cpu;
            w.scatterWall += Ms(wall, Clock::now());
        }
        ACL_CHECK(aclrtRecordEvent(events_[b].done, stream));
    }

    void Submit(int id, bool profile)
    {
        auto& w = workers_[id];
        w = {};
        try {
            const double cpu = profile ? CpuMs() : 0;
            // Each lane and both of its slots always belong to the same thread.
            if (pipe_) {
                for (int b = id; b < kLanes; b += threads_) { Stage(b, w, profile); }
            }
            for (int b = id; b < blocks_; b += threads_) {
                const int next = pipe_ ? b + kLanes : b;
                if (next < blocks_) { Stage(next, w, profile); }
                Scatter(b, w, profile);
            }
            if (profile) { w.cpu = CpuMs() - cpu; }
        } catch (...) {
            w.error = std::current_exception();
        }
    }

    void Loop(int id)
    {
        const auto code = aclrtSetCurrentContext(context_);
        int seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mu_);
            start_.wait(lock, [&] { return stopping_ || seen != generation_; });
            if (stopping_) { return; }
            seen = generation_;
            const bool profile = profile_;
            lock.unlock();
            if (code == ACL_SUCCESS) {
                Submit(id, profile);
            } else {
                workers_[id].error = std::make_exception_ptr(
                    std::runtime_error("aclrtSetCurrentContext rc=" + std::to_string(code)));
            }
            lock.lock();
            if (--pending_ == 0) { finished_.notify_one(); }
        }
    }

    int blocks_, threads_;
    bool pipe_;
    Launch launch_;
    std::array<int32_t, kIO> sizes_{};
    std::array<Lane, kLanes> lanes_{};
    std::array<Worker, kLanes> workers_{};
    std::vector<EventPair> events_;
    std::vector<Transfer> plan_;
    void *host_{}, *output_{};
    aclrtContext context_{};
    std::mutex mu_;
    std::condition_variable start_, finished_;
    int generation_{}, pending_{};
    bool stopping_{}, profile_{};
    std::vector<std::thread> pool_;
};
}  // namespace

// Exactly one experiment per subprocess. Torch owns ACL initialization for Triton.
extern "C" int RunScatter(int device, int blocks, int threads, int pipeline, int warmup, int rounds,
                          const int32_t* sizes, aclrtStream* streams, Prepare prepare,
                          Launch launch, Sample* samples)
{
    try {
        if (blocks < 4 || blocks > 512 || blocks % kLanes || threads < 1 || kLanes % threads ||
            warmup < 0 || rounds < 1 || (launch && (threads != 1 || !prepare || !streams))) {
            throw std::invalid_argument("invalid scatter configuration");
        }
        if (!launch) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            Benchmark bench(blocks, threads, pipeline, launch);
            bench.Setup(sizes, streams, prepare);
            for (int profile = 0; profile <= 1; ++profile) {
                bench.Seed(1 + 2 * profile);
                bench.Round(false);  // also compiles Triton before timing
                bench.Verify();
                for (int i = 0; i < warmup; ++i) { bench.Round(false); }
                // A missed copy must not be masked by identical warmup output.
                bench.Seed(2 + 2 * profile);
                for (int i = 0; i < rounds; ++i) {
                    samples[profile * rounds + i] = bench.Round(profile);
                }
                bench.Verify();
            }
        }
        if (!launch) {
            ACL_CHECK(aclrtResetDevice(device));
            ACL_CHECK(aclFinalize());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "scatter experiment failed: %s\n", e.what());
        return 1;
    }
}
