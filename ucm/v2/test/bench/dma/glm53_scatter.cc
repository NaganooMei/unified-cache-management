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

// Keep values in sync with the Python launcher.
enum class Mode { Bounce = 0, Pipeline, PackedH2D, ResidentScatter, DirectH2D };
struct Span {
    uint64_t cpuStartNs{}, cpuEndNs{}, deviceStartUs{}, deviceEndUs{};
};
struct Trace {
    Span h2d, scatter;
};
struct Markers {
    aclrtEvent first{}, last{};
    Span* span{};

    void Setup(Span& target);

    void Begin(aclrtStream stream);
    void End(aclrtStream stream);
    void Read();
};

void Check(aclError code, const char* op)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(op) + " rc=" + std::to_string(code));
    }
}
#define ACL_CHECK(expr) Check((expr), #expr)

void Markers::Setup(Span& target)
{
    span = &target;
    ACL_CHECK(aclrtCreateEventExWithFlag(&first, ACL_EVENT_TIME_LINE));
    ACL_CHECK(aclrtCreateEventExWithFlag(&last, ACL_EVENT_TIME_LINE));
}
uint64_t WallNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
        .count();
}
void Markers::Begin(aclrtStream stream)
{
    ACL_CHECK(aclrtRecordEvent(first, stream));
    span->cpuStartNs = WallNs();
}
void Markers::End(aclrtStream stream)
{
    span->cpuEndNs = WallNs();
    ACL_CHECK(aclrtRecordEvent(last, stream));
}
void Markers::Read()
{
    ACL_CHECK(aclrtEventGetTimestamp(first, &span->deviceStartUs));
    ACL_CHECK(aclrtEventGetTimestamp(last, &span->deviceEndUs));
}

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
    Benchmark(int blocks, int threads, Mode mode, Launch launch)
        : blocks_(blocks),
          threads_(threads),
          mode_(mode),
          pipe_(mode == Mode::Pipeline),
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
        for (auto& m : markers_) {
            if (m.first) { aclrtDestroyEvent(m.first); }
            if (m.last) { aclrtDestroyEvent(m.last); }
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
            if (H2DOnly()) { continue; }
            for (int j = 0; j < (DoubleBuffer() ? 2 : 1); ++j) {
                ACL_CHECK(aclrtMalloc(&lane.slot[j], kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }
        for (auto& p : events_) {
            ACL_CHECK(aclrtCreateEvent(&p.done));
            if (pipe_) { ACL_CHECK(aclrtCreateEvent(&p.ready)); }
        }
        for (int b = 0; b < blocks_; ++b) {
            size_t offset = 0;
            const auto source = H2DOnly() ? static_cast<Byte*>(host_) + b * kStride : Slot(b);
            for (int i = 0; i < kIO; ++i) {
                plan_[b * kIO + i] = {
                    reinterpret_cast<uint64_t>(source) + offset,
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
        if (mode_ == Mode::ResidentScatter) {
            // Preload both staging slots per lane. Repeat these sources, never destinations.
            for (int b = 0; b < std::min(blocks_, 2 * kLanes); ++b) {
                ACL_CHECK(aclrtMemcpy(Slot(b), kPayload, data + b * kStride, kPayload,
                                      ACL_MEMCPY_HOST_TO_DEVICE));
            }
        }
    }

    void Verify()
    {
        // Independently reconstruct [io][block] in bounded host windows.
        std::vector<Byte> readback(8 << 20);
        if (mode_ == Mode::PackedH2D) {
            for (int b = 0; b < blocks_; ++b) {
                auto* src = static_cast<Byte*>(output_) + b * kPayload;
                ACL_CHECK(aclrtMemcpy(readback.data(), readback.size(), src, kPayload,
                                      ACL_MEMCPY_DEVICE_TO_HOST));
                if (std::memcmp(static_cast<Byte*>(host_) + b * kStride, readback.data(),
                                kPayload)) {
                    throw std::runtime_error("packed H2D mismatch at block " + std::to_string(b));
                }
            }
            return;
        }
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
                    const int source =
                        mode_ == Mode::ResidentScatter ? (first + j) % (2 * kLanes) : first + j;
                    auto* expected = static_cast<Byte*>(host_) + source * kStride + offset;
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

    double TraceRound(Trace* spans)
    {
        // No profiling events on the throughput path. Each marker pair is on the
        // same stream, inside the dependency edges and outside the CPU interval.
        markers_.resize(2 * blocks_);
        for (int b = 0; b < blocks_; ++b) {
            markers_[2 * b].Setup(spans[b].h2d);
            markers_[2 * b + 1].Setup(spans[b].scatter);
        }
        const auto sample = Round(false);
        for (auto& lane : lanes_) {
            ACL_CHECK(aclrtSynchronizeStream(lane.copy));
            ACL_CHECK(aclrtSynchronizeStream(lane.scatter));
        }
        for (auto& m : markers_) { m.Read(); }
        Verify();
        return sample.elapsedMs;
    }

private:
    bool H2DOnly() const { return mode_ == Mode::PackedH2D || mode_ == Mode::DirectH2D; }
    bool DoubleBuffer() const { return pipe_ || mode_ == Mode::ResidentScatter; }
    void* Slot(int b) const
    {
        return lanes_[b % kLanes].slot[DoubleBuffer() ? ((b / kLanes) % 2) : 0];
    }

    void Direct(int b, Worker& w, bool profile)
    {
        auto stream = lanes_[b % kLanes].copy;
        const double cpu = profile ? CpuMs() : 0;
        if (mode_ == Mode::PackedH2D) {
            auto* dst = static_cast<Byte*>(output_) + b * kPayload;
            auto* src = static_cast<Byte*>(host_) + b * kStride;
            ACL_CHECK(
                aclrtMemcpyAsync(dst, kPayload, src, kPayload, ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ++w.copies;
        } else {
            for (int i = 0; i < kIO; ++i) {
                const auto& io = plan_[b * kIO + i];
                ACL_CHECK(aclrtMemcpyAsync(reinterpret_cast<void*>(io.dst), sizes_[i],
                                           reinterpret_cast<const void*>(io.src), sizes_[i],
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
            }
            w.copies += kIO;
        }
        if (profile) { w.h2d += CpuMs() - cpu; }
        ACL_CHECK(aclrtRecordEvent(events_[b].done, stream));
    }

    void Stage(int b, Worker& w, bool profile)
    {
        auto stream = lanes_[b % kLanes].copy;
        if (pipe_ && b >= 2 * kLanes) {
            ACL_CHECK(aclrtStreamWaitEvent(stream, events_[b - 2 * kLanes].done));
        }
        auto* src = static_cast<Byte*>(host_) + b * kStride;
        if (!markers_.empty()) { markers_[2 * b].Begin(stream); }
        const double cpu = profile ? CpuMs() : 0;
        ACL_CHECK(
            aclrtMemcpyAsync(Slot(b), kPayload, src, kPayload, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (profile) { w.h2d += CpuMs() - cpu; }
        ++w.copies;
        if (!markers_.empty()) { markers_[2 * b].End(stream); }
        if (pipe_) { ACL_CHECK(aclrtRecordEvent(events_[b].ready, stream)); }
    }

    void Scatter(int b, Worker& w, bool profile)
    {
        auto stream = lanes_[b % kLanes].scatter;
        if (pipe_) { ACL_CHECK(aclrtStreamWaitEvent(stream, events_[b].ready)); }
        if (!markers_.empty()) { markers_[2 * b + 1].Begin(stream); }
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
        if (!markers_.empty()) { markers_[2 * b + 1].End(stream); }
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
                if (H2DOnly()) {
                    Direct(b, w, profile);
                    continue;
                }
                const int next = pipe_ ? b + kLanes : b;
                if (mode_ != Mode::ResidentScatter && next < blocks_) { Stage(next, w, profile); }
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
    Mode mode_;
    bool pipe_;
    Launch launch_;
    std::array<int32_t, kIO> sizes_{};
    std::array<Lane, kLanes> lanes_{};
    std::array<Worker, kLanes> workers_{};
    std::vector<EventPair> events_;
    std::vector<Markers> markers_;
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
extern "C" int RunScatter(int device, int blocks, int threads, int mode, int warmup, int rounds,
                          const int32_t* sizes, aclrtStream* streams, Prepare prepare,
                          Launch launch, Sample* samples, Trace* trace, double* traceMs)
{
    try {
        if (blocks < 4 || blocks > 512 || blocks % kLanes || threads < 1 || kLanes % threads ||
            warmup < 0 || rounds < 1 || mode < 0 || mode > 4 ||
            (trace && (mode != int(Mode::Pipeline) || !traceMs)) ||
            (launch && (threads != 1 || !prepare || !streams || mode == int(Mode::PackedH2D) ||
                        mode == int(Mode::DirectH2D)))) {
            throw std::invalid_argument("invalid scatter configuration");
        }
        if (!launch) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            Benchmark bench(blocks, threads, static_cast<Mode>(mode), launch);
            bench.Setup(sizes, streams, prepare);
            for (int profile = 0; !trace && profile <= 1; ++profile) {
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
            if (trace) {
                // Profiling runs in a separate process so any timing API or
                // device event limit cannot invalidate the bandwidth samples.
                bench.Seed(1);
                for (int i = 0; i <= warmup; ++i) { bench.Round(false); }
                bench.Seed(5);
                *traceMs = bench.TraceRound(trace);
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
