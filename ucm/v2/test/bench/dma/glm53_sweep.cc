// SPDX-License-Identifier: Apache-2.0
// Standalone A5 H2D microbenchmarks. See GLM53_SWEEP.md.
#include "glm53_sweep_host.h"
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <thread>

#ifdef SWEEP_DAVID
#include "third_party/memfabric/david.h"
#elif defined(SWEEP_HAL)
#include "third_party/mooncake/ubdma_copy.h"
namespace mooncake {
extern std::atomic<size_t> conversions, doorbells, totalWqes, cqeReports;
extern std::atomic<uint64_t> convertNs, sendNs, capacityNs;
}
#elif defined(SWEEP_KERNEL)
extern "C" void LaunchSweep(void*, uint8_t*, uint8_t*, uint32_t, uint32_t);
#endif

namespace {
struct Options {
    int device, node, blocks, warmup, rounds, repeat;
    std::string engine, mem, mode;
    int streams, dim, sorted;
};

struct Sample {
    double convert = 0, send = 0, capacity = 0, inner = 0, innerCpu = 0, waitCpu = 0;
    size_t descriptors = 0, calls = 0, drains = 0, reports = 0, retries = 0;
    size_t records = 0, eventQueries = 0, eventSyncs = 0;
    double wall = 0, wait = 0, cpu = 0, sort = 0;
    std::array<double, kLayers> layerMs{};
    size_t bytes = 0, ios = 0, copies = 0, launches = 0, uploads = 0, syncs = 0;
    size_t converts = 0, sends = 0, queues = 0, polls = 0;
};

#ifdef SWEEP_HAL
void PinCurrentThread(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        throw std::runtime_error("pthread_setaffinity_np failed for CPU " + std::to_string(cpu));
    }
}

std::vector<int> ParseCsvInts(const char* s)
{
    std::vector<int> out;
    if (!s || !*s) { return out; }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(std::stoi(item)); }
    }
    return out;
}

class UbWorkerPool {
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> workers_;
    bool stop_ = false;

public:
    std::atomic<uint64_t> workerCpuNs{0};

    explicit UbWorkerPool(const std::vector<int>& workerCpus)
    {
        workers_.reserve(workerCpus.size());
        for (size_t idx = 0; idx < workerCpus.size(); ++idx) {
            const int cpu = workerCpus[idx];
            workers_.emplace_back([this, idx, cpu] {
                PinCurrentThread(cpu);
                std::printf("ub_worker=%zu cpu=%d\n", idx, sched_getcpu());
                for (;;) {
                    std::function<void()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                        if (stop_ && queue_.empty()) { return; }
                        fn = std::move(queue_.front());
                        queue_.pop_front();
                    }
                    const double t0 = CpuMs();
                    fn();
                    const double dtMs = CpuMs() - t0;
                    if (dtMs > 0.0) {
                        workerCpuNs.fetch_add(static_cast<uint64_t>(dtMs * 1e6),
                                              std::memory_order_relaxed);
                    }
                }
            });
        }
    }

    void Submit(std::function<void()> fn)
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    ~UbWorkerPool()
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) { t.join(); }
        }
    }
};
#endif

double Ms(Clock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

class Sweep : public Glm53Layout {
    const Options opt_;
    SweepHost region_;
    std::array<aclrtStream, kMaxLanes> streams_{};
    std::vector<int> order_;
    struct Group {
        int first, count;
        size_t bytes;
    };
    std::vector<Group> groups_;
    uint64_t* targets_ = nullptr;
    Byte* tables_ = nullptr;
    std::vector<size_t> groupTableOffset_;
    std::vector<size_t> groupSlotStride_;
    size_t totalTableEntries_ = 0;
    std::vector<aclrtEvent> events_;
    std::vector<void*> dst_;
    const bool trace_ = std::getenv("GLM53_TRACE") != nullptr;
    const bool window_ = std::getenv("GLM53_WINDOW") != nullptr;
    const bool queueProbe_ = std::getenv("GLM53_QUEUE") != nullptr;
    const bool strict_ = std::getenv("GLM53_STRICT") != nullptr;
    const bool timingV4_ = std::getenv("GLM53_TIMING_V4") != nullptr;
    const bool perBlock_ = std::getenv("GLM53_PER_BLOCK") != nullptr;
    std::vector<Byte> reference_;
    Byte* source_ = nullptr;
#ifdef SWEEP_DAVID
    // One or more internal HybmStreams on the submitting thread (multi-SQ parallel scaling in v3/v4).
    std::vector<std::unique_ptr<ock::mf::HybmStream>> sdmas_;
    std::vector<bool> activeSdma_;
    std::vector<std::vector<uint32_t>> expectedTasksPerSq_;
    size_t expectedReports_ = 0;
    const int prefix_ = std::getenv("GLM53_PREFIX") ? std::stoi(std::getenv("GLM53_PREFIX")) : 0;
    const bool cqe_ = std::getenv("GLM53_CQE") != nullptr;
    const bool davidRetry_ = std::getenv("GLM53_DAVID_RETRY") != nullptr;
    const uint32_t davidHeadUpd_ =
        std::getenv("GLM53_DAVID_HEAD_UPDATE")
            ? static_cast<uint32_t>(std::stoul(std::getenv("GLM53_DAVID_HEAD_UPDATE")))
            : 0U;
    const bool davidRtSq_ = std::getenv("GLM53_DAVID_RT_SQ") != nullptr;
    const bool davidNbPoll_ = std::getenv("GLM53_DAVID_NB_POLL") != nullptr;
    const size_t davidQueues_ =
        std::getenv("GLM53_DAVID_QUEUES") ? std::stoul(std::getenv("GLM53_DAVID_QUEUES")) : 1U;

    void SyncDavid(Sample* s = nullptr)
    {
        if (perBlock_ || davidNbPoll_) {
            std::vector<size_t> doneIdx(sdmas_.size(), 0U);
            size_t remaining = 0U;
            for (size_t q = 0; q < sdmas_.size(); ++q) {
                remaining += expectedTasksPerSq_[q].size();
            }
            std::vector<uint32_t> got;
            got.reserve(32U);
            const auto deadline = Clock::now() + std::chrono::seconds(10);
            while (remaining > 0U) {
                bool progressed = false;
                for (size_t q = 0; q < sdmas_.size(); ++q) {
                    if (doneIdx[q] >= expectedTasksPerSq_[q].size()) { continue; }
                    got.clear();
                    ACL_CHECK(sdmas_[q]->PollBlockCqes(got));
                    for (uint32_t tid : got) {
                        if (doneIdx[q] >= expectedTasksPerSq_[q].size() ||
                            tid != expectedTasksPerSq_[q][doneIdx[q]]) {
                            const uint32_t expTid =
                                doneIdx[q] < expectedTasksPerSq_[q].size()
                                    ? expectedTasksPerSq_[q][doneIdx[q]]
                                    : UINT32_MAX;
                            throw std::runtime_error(
                                "David CQE task mismatch sq=" + std::to_string(q) +
                                " got=" + std::to_string(tid) +
                                " expected=" + std::to_string(expTid));
                        }
                        ++doneIdx[q];
                        --remaining;
                        if (s && perBlock_) { ++s->eventSyncs; }
                        progressed = true;
                    }
                }
                if (!progressed && remaining > 0U) {
                    if (Clock::now() >= deadline) {
                        for (size_t q = 0; q < sdmas_.size(); ++q) {
                            if (doneIdx[q] < expectedTasksPerSq_[q].size()) {
                                sdmas_[q]->Snapshot("nb_poll_timeout");
                            }
                        }
                        throw std::runtime_error("David non-blocking CQE poll timed out, remaining=" +
                                                 std::to_string(remaining));
                    }
                    std::this_thread::yield();
                }
            }
            for (auto& v : expectedTasksPerSq_) { v.clear(); }
            return;
        }
        for (size_t q = 0; q < sdmas_.size(); ++q) {
            if (!activeSdma_[q]) { continue; }
            if (queueProbe_ && trace_) { sdmas_[q]->Snapshot("before"); }
            const auto rc = sdmas_[q]->Synchronize();
            if (queueProbe_ && (trace_ || rc)) { sdmas_[q]->Snapshot(rc ? "error" : "after"); }
            ACL_CHECK(rc);
        }
    }

    void SubmitDavidGroup(const Group& g, Sample& s)
    {
        if (queueProbe_) {
            const int limit = prefix_ ? prefix_ : blocks_ * g.count;
            const size_t qCount = sdmas_.size();
            if (perBlock_) {
                const int maxBlocksPerSq = std::max(1, 1024 / g.count);
                const int waveBlocks = std::min(blocks_, int(qCount) * maxBlocksPerSq);
                for (int waveB = 0; waveB < blocks_; waveB += waveBlocks) {
                    const int waveEnd = std::min(blocks_, waveB + waveBlocks);
                    for (auto& v : expectedTasksPerSq_) { v.clear(); }
                    std::fill(activeSdma_.begin(), activeSdma_.end(), false);
                    for (int p = waveB; p < waveEnd; ++p) {
                        const size_t q = size_t(p - waveB) % qCount;
                        const int b = order_[p];
                        const auto* baseIn = source_ + size_t(hostId_[b]) * kStride;
                        uint32_t lastTaskId = 0U;
                        for (int j = 0; j < g.count; ++j) {
                            const auto& t = tensors_[g.first + j];
                            const bool lastOfBlk = (j + 1 == g.count);
                            // Per-block independent Send + per-block wrCqe=1 on block's last SQE.
                            ACL_CHECK(ock::mf::SubmitDavid(
                                sdmas_[q].get(), DisjointOutput(t, dstId_[b]), baseIn + t.packed,
                                t.bytes, true, lastOfBlk, lastOfBlk, &lastTaskId));
                        }
                        activeSdma_[q] = true;
                        expectedTasksPerSq_[q].push_back(lastTaskId);
                        if (cqe_) { ++expectedReports_; }
                    }
                    if (waveEnd < blocks_) {
                        const double c0 = CpuMs();
                        const auto begin = Clock::now();
                        SyncDavid(&s);
                        s.inner += Ms(begin);
                        s.innerCpu += CpuMs() - c0;
                        ++s.drains;
                    }
                }
                s.queues = qCount;
                return;
            }
            if (qCount == 1U) {
                activeSdma_[0] = limit > 0;
                for (int n = 0; n < limit; ++n) {
                    const auto& t = tensors_[g.first + (n % g.count)];
                    const int b = order_[n / g.count];
                    const auto* in = source_ + size_t(hostId_[b]) * kStride + t.packed;
                    // For the 2049 probe cross slot zero BEFORE the second sync.
                    const bool cut = prefix_ ? n + 1 == 1024 : (n + 1) % 1024 == 0;
                    const bool end = cut || n + 1 == limit;
                    if (end && cqe_) { ++expectedReports_; }
                    ACL_CHECK(ock::mf::SubmitDavid(sdmas_[0].get(), DisjointOutput(t, dstId_[b]),
                                                   in, t.bytes, true, end));
                    if (end && n + 1 < limit) {
                        const double c0 = CpuMs();
                        const auto begin = Clock::now();
                        SyncDavid(&s);
                        s.inner += Ms(begin);
                        s.innerCpu += CpuMs() - c0;
                        ++s.drains;
                    }
                }
                s.queues = 1;
                return;
            }
            const int waveCap = int(qCount) * 1024;
            for (int waveStart = 0; waveStart < limit; waveStart += waveCap) {
                const int waveOps = std::min(limit - waveStart, waveCap);
                const int base = waveOps / int(qCount);
                const int rem = waveOps % int(qCount);
                int cursor = waveStart;
                if (davidNbPoll_) {
                    for (auto& v : expectedTasksPerSq_) { v.clear(); }
                }
                std::fill(activeSdma_.begin(), activeSdma_.end(), false);
                for (size_t q = 0; q < qCount; ++q) {
                    const int cnt = base + (int(q) < rem ? 1 : 0);
                    if (cnt == 0) { continue; }
                    activeSdma_[q] = true;
                    if (cqe_) { ++expectedReports_; }
                    uint32_t lastTaskId = 0U;
                    for (int k = 0; k < cnt; ++k, ++cursor) {
                        const auto& t = tensors_[g.first + (cursor % g.count)];
                        const int b = order_[cursor / g.count];
                        const auto* in = source_ + size_t(hostId_[b]) * kStride + t.packed;
                        const bool end = (k + 1 == cnt);
                        ACL_CHECK(ock::mf::SubmitDavid(sdmas_[q].get(),
                                                       DisjointOutput(t, dstId_[b]), in, t.bytes,
                                                       true, end, false, &lastTaskId));
                    }
                    if (davidNbPoll_) { expectedTasksPerSq_[q].push_back(lastTaskId); }
                }
                if (waveStart + waveOps < limit) {
                    const double c0 = CpuMs();
                    const auto begin = Clock::now();
                    SyncDavid(&s);
                    s.inner += Ms(begin);
                    s.innerCpu += CpuMs() - c0;
                    ++s.drains;
                }
            }
            s.queues = qCount;
            return;
        }
        activeSdma_[0] = true;
        auto* base = source_;
        uintptr_t src = 0, dst = 0;
        size_t len = 0;
        auto flush = [&] {
            if (len) {
                if (window_ && ock::mf::davidSends && ock::mf::davidSends % 1024 == 0) {
                    ACL_CHECK(sdmas_[0]->Synchronize());
                }
                ACL_CHECK(ock::mf::SubmitDavid(sdmas_[0].get(), reinterpret_cast<void*>(dst),
                                               reinterpret_cast<const void*>(src), len));
            }
        };
        // Same coalescing rule as HostDataOpSDMA::BatchCopyG2G.
        for (int b : order_) {
            for (int i = g.first; i < g.first + g.count; ++i) {
                const auto& t = tensors_[i];
                auto in =
                    reinterpret_cast<uintptr_t>(base + size_t(hostId_[b]) * kStride + t.packed);
                auto out = reinterpret_cast<uintptr_t>(DisjointOutput(t, dstId_[b]));
                if (len && src + len == in && dst + len == out) {
                    len += t.bytes;
                } else {
                    flush();
                    src = in;
                    dst = out;
                    len = t.bytes;
                }
            }
        }
        flush();
        s.queues = 1;
    }
#elif defined(SWEEP_HAL)
    const size_t windowIO_ = queueProbe_ ? std::stoul(std::getenv("GLM53_QUEUE")) : kIO;
    const size_t ubThreads_ =
        std::getenv("GLM53_UB_THREADS") ? std::stoul(std::getenv("GLM53_UB_THREADS")) : 1U;
    const bool ubCqe_ = std::getenv("GLM53_UB_CQE") != nullptr;
    std::unique_ptr<UbWorkerPool> ubPool_;
    mooncake::UbDmaCopyEngine hal_;
    std::vector<mooncake::UbDmaCopyOp> ops_;
    std::vector<mooncake::UbDmaSlotTarget> tickets_;
#endif

    void MakeGroups()
    {
        if (opt_.mode == "whole") {
            groups_.push_back({0, kIO, kPayload});
            return;
        }
        for (int i = 0; i < kIO;) {
            const int n = tensors_[i].bytes == kIndex ? 3 : 1;
            groups_.push_back({i, n, n == 3 ? kIndex + kScale + kAttention : kAttention});
            i += n;
        }
        if (groups_.size() != kLayers) { throw std::logic_error("layer count"); }
    }

    // When sorted, the p-th block is physical Host slot p. Precompute only
    // invariant source addresses. The logical pairing is sorted every round.
    void SetUpTables()
    {
        if (perBlock_) {
            groupTableOffset_.clear();
            groupSlotStride_.clear();
            totalTableEntries_ = 0;
            for (const auto& g : groups_) {
                // Pad each block's table slice to 4 uint64s (32 B targets / 64 B sources)
                // so every per-block kernel launch gets 32B/64B-aligned GM buffers.
                const size_t stride = size_t((g.count + 3) / 4) * 4U;
                groupTableOffset_.push_back(totalTableEntries_);
                groupSlotStride_.push_back(stride);
                totalTableEntries_ += size_t(blocks_) * stride;
            }
            const size_t bytes = sizeof(uint64_t) * totalTableEntries_;
            void* host = nullptr;
            ACL_CHECK(aclrtMallocHost(&host, bytes));
            targets_ = static_cast<uint64_t*>(host);
            void* device = nullptr;
            ACL_CHECK(aclrtMalloc(&device, 3 * bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            tables_ = static_cast<Byte*>(device);
            std::vector<uint64_t> src(2 * totalTableEntries_, 0ULL);
            for (size_t gi = 0; gi < groups_.size(); ++gi) {
                const auto& g = groups_[gi];
                const size_t baseOff = groupTableOffset_[gi];
                const size_t stride = groupSlotStride_[gi];
                for (int p = 0; p < blocks_; ++p) {
                    const auto base = reinterpret_cast<uint64_t>(source_) +
                                      size_t(opt_.sorted ? p : hostId_[p]) * kStride;
                    const size_t entryBase = baseOff + size_t(p) * stride;
                    for (int j = 0; j < g.count; ++j) {
                        const auto& t = tensors_[g.first + j];
                        src[2 * (entryBase + j)] = base + t.packed;
                        src[2 * (entryBase + j) + 1] = t.bytes;
                    }
                }
            }
            ACL_CHECK(
                aclrtMemcpy(tables_, 2 * bytes, src.data(), 2 * bytes, ACL_MEMCPY_HOST_TO_DEVICE));
            return;
        }
        const size_t bytes = sizeof(uint64_t) * kIO * blocks_;
        void* host = nullptr;
        ACL_CHECK(aclrtMallocHost(&host, bytes));
        targets_ = static_cast<uint64_t*>(host);
        void* device = nullptr;
        ACL_CHECK(aclrtMalloc(&device, 3 * bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        tables_ = static_cast<Byte*>(device);
        std::vector<uint64_t> src;
        src.reserve(2 * kIO * blocks_);
        for (auto g : groups_) {
            for (int lane = 0; lane < opt_.streams; ++lane) {
                for (int p = lane; p < blocks_; p += opt_.streams) {
                    auto base = reinterpret_cast<uint64_t>(source_) +
                                size_t(opt_.sorted ? p : hostId_[p]) * kStride;
                    for (int i = g.first; i < g.first + g.count; ++i) {
                        src.push_back(base + tensors_[i].packed);
                        src.push_back(tensors_[i].bytes);
                    }
                }
            }
        }
        ACL_CHECK(
            aclrtMemcpy(tables_, 2 * bytes, src.data(), 2 * bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    void Submit(const Group& g, int groupIdx, Sample& s)
    {
        [[maybe_unused]] const int lanes = opt_.streams;
        (void)groupIdx;
#ifdef SWEEP_DAVID
        SubmitDavidGroup(g, s);
#elif defined(SWEEP_HAL)
        using namespace mooncake;
        ops_.clear();
        for (int b : order_) {
            for (int i = g.first; i < g.first + g.count; ++i) {
                const auto& t = tensors_[i];
                ops_.push_back({reinterpret_cast<uint64_t>(Input(b) + t.packed),
                                reinterpret_cast<uint64_t>(DisjointOutput(t, dstId_[b])), t.bytes});
            }
        }
        // An independent bounded variant uses the same UB DMA engine and polling.
        auto send = [&](auto& ops) {
            if (queueProbe_ && trace_) {
                std::fprintf(stderr, "ub_window=%zu ios=%zu threads=%zu cqe=%d\n", s.drains,
                             ops.size(), ubThreads_, int(ubCqe_));
            }
            tickets_.clear();
            mooncake::UbDmaCopyEngine::TaskRunner runner{};
            size_t concurrency = 0U;
            if (ubPool_) {
                runner = [this](std::function<void()> fn) { ubPool_->Submit(std::move(fn)); };
                concurrency = ubThreads_ - 1U;
            }
            const auto rc = hal_.Submit(true, ops, runner, tickets_, concurrency);
            if (rc == UbDmaSubmitResult::kFallbackAcl) {
                throw std::runtime_error("HAL requested ACL fallback (not executed)");
            }
            if (rc != UbDmaSubmitResult::kSubmitted || tickets_.empty()) {
                throw std::runtime_error("HAL submit failed");
            }
            s.queues = std::max(s.queues, tickets_.size());
        };
        if (!window_ || (queueProbe_ && windowIO_ >= ops_.size())) {
            send(ops_);
        } else {
            std::vector<UbDmaCopyOp> chunk;
            for (size_t i = 0; i < ops_.size(); i += windowIO_) {
                if (i) {
                    const auto begin = Clock::now();
                    Drain(s);
                    s.inner += Ms(begin);
                }
                chunk.assign(ops_.begin() + i, ops_.begin() + std::min(i + windowIO_, ops_.size()));
                send(chunk);
            }
        }
#elif defined(SWEEP_KERNEL)
        if (perBlock_) {
            auto* dst = tables_ + 2 * sizeof(uint64_t) * totalTableEntries_;
            const size_t baseOff = groupTableOffset_[groupIdx];
            const size_t stride = groupSlotStride_[groupIdx];
            const uint32_t dim = static_cast<uint32_t>(std::min(opt_.dim, g.count));
            for (int p = 0; p < blocks_; ++p) {
                const int l = p % lanes;
                const int id = dstId_[order_[p]];
                const size_t entryBase = baseOff + size_t(p) * stride;
                for (int j = 0; j < g.count; ++j) {
                    targets_[entryBase + j] =
                        reinterpret_cast<uint64_t>(DisjointOutput(tensors_[g.first + j], id));
                }
                ACL_CHECK(aclrtMemcpyAsync(dst + entryBase * 8, size_t(g.count) * 8,
                                           targets_ + entryBase, size_t(g.count) * 8,
                                           ACL_MEMCPY_HOST_TO_DEVICE, streams_[l]));
                ++s.uploads;
                LaunchSweep(streams_[l], tables_ + 16 * entryBase, dst + 8 * entryBase,
                            static_cast<uint32_t>(g.count), dim);
                ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
                ++s.launches;
                ACL_CHECK(aclrtRecordEvent(events_[p], streams_[l]));
                ++s.records;
            }
        } else {
            const size_t per = (blocks_ / lanes) * g.count;
            const size_t start = size_t(g.first) * blocks_;
            auto* dst = tables_ + 2 * sizeof(uint64_t) * kIO * blocks_;
            for (int p = 0; p < blocks_; ++p) {
                const int id = dstId_[order_[p]];
                const size_t row = start + (p % lanes) * per + (p / lanes) * g.count;
                for (int j = 0; j < g.count; ++j) {
                    targets_[row + j] =
                        reinterpret_cast<uint64_t>(DisjointOutput(tensors_[g.first + j], id));
                }
            }
            for (int l = 0; l < lanes; ++l) {
                const size_t off = start + l * per;
                ACL_CHECK(aclrtMemcpyAsync(dst + off * 8, per * 8, targets_ + off, per * 8,
                                           ACL_MEMCPY_HOST_TO_DEVICE, streams_[l]));
                ++s.uploads;
            }
            for (int l = 0; l < lanes; ++l) {
                const size_t off = start + l * per;
                LaunchSweep(streams_[l], tables_ + 16 * off, dst + 8 * off, per, opt_.dim);
                ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
                ++s.launches;
            }
        }
        (void)groupIdx;
#else
        (void)groupIdx;
        if (isPacked_) {
            for (int p = 0; p < blocks_; ++p) {
                const int b = order_[p];
                ACL_CHECK(aclrtMemcpyAsync(PackedOutput(dstId_[b]), kPayload, Input(b), kPayload,
                                           ACL_MEMCPY_HOST_TO_DEVICE, streams_[p % lanes]));
                ++s.copies;
            }
        } else {
            for (int p = 0; p < blocks_; ++p) {
                for (int j = 0; j < g.count; ++j) {
                    dst_[p * g.count + j] =
                        DisjointOutput(tensors_[g.first + j], dstId_[order_[p]]);
                }
            }
            const auto direction = opt_.engine == "d2d" ? ACL_MEMCPY_DEVICE_TO_DEVICE
                                                        : ACL_MEMCPY_HOST_TO_DEVICE;
            for (int p = 0; p < blocks_; ++p) {
                auto* in = source_ + size_t(hostId_[order_[p]]) * kStride;
                for (int j = 0; j < g.count; ++j) {
                    const auto& t = tensors_[g.first + j];
                    ACL_CHECK(aclrtMemcpyAsync(dst_[p * g.count + j], t.bytes, in + t.packed,
                                               t.bytes, direction, streams_[p % lanes]));
                    ++s.copies;
                }
                if (perBlock_) {
                    ACL_CHECK(aclrtRecordEvent(events_[p], streams_[p % lanes]));
                    ++s.records;
                }
            }
        }
#endif
        s.ios += blocks_ * g.count;
        s.bytes += blocks_ * g.bytes;
    }

    void Drain(Sample& s)
    {
        ++s.drains;
#ifdef SWEEP_DAVID
        SyncDavid(&s);
#elif defined(SWEEP_HAL)
        auto deadline = Clock::now() + std::chrono::seconds(30);
        for (;;) {
            ++s.polls;
            auto rc = hal_.Poll(tickets_);
            if (rc == mooncake::UbDmaPollResult::kCompleted) { break; }
            if (rc == mooncake::UbDmaPollResult::kFailed || Clock::now() > deadline) {
                hal_.ResetOnError();
                throw std::runtime_error("HAL poll failed or timed out");
            }
        }
#else
        if (perBlock_) {
            for (int p = 0; p < blocks_; ++p) {
                aclrtEventRecordedStatus state = ACL_EVENT_RECORDED_STATUS_NOT_READY;
                for (;;) {
                    ++s.eventQueries;
                    ACL_CHECK(aclrtQueryEventStatus(events_[p], &state));
                    if (state != ACL_EVENT_RECORDED_STATUS_NOT_READY) { break; }
                    std::this_thread::yield();
                }
                ACL_CHECK(aclrtSynchronizeEvent(events_[p]));
                ++s.eventSyncs;
            }
        } else {
            for (int j = 0; j < opt_.streams; ++j) {
                ACL_CHECK(aclrtSynchronizeStream(streams_[j]));
                ++s.syncs;
            }
        }
#endif
    }

    Sample Round(unsigned seed)
    {
        std::iota(dstId_.begin(), dstId_.end(), 0);
        std::shuffle(dstId_.begin(), dstId_.end(), std::mt19937(seed));
        std::iota(order_.begin(), order_.end(), 0);
        Sample s;
#ifdef SWEEP_DAVID
        expectedReports_ = 0;
        ock::mf::davidSends = ock::mf::davidQueries = 0;
        ock::mf::davidCalls = ock::mf::davidReports = ock::mf::davidRetries = 0;
        ock::mf::davidSendMs = 0;
#elif defined(SWEEP_HAL)
        mooncake::conversions.store(0U, std::memory_order_relaxed);
        mooncake::doorbells.store(0U, std::memory_order_relaxed);
        mooncake::totalWqes.store(0U, std::memory_order_relaxed);
        mooncake::cqeReports.store(0U, std::memory_order_relaxed);
        mooncake::convertNs.store(0U, std::memory_order_relaxed);
        mooncake::sendNs.store(0U, std::memory_order_relaxed);
        mooncake::capacityNs.store(0U, std::memory_order_relaxed);
        if (ubPool_) { ubPool_->workerCpuNs.store(0U, std::memory_order_relaxed); }
#endif
        const double cpu = CpuMs();
        const auto start = Clock::now();
        if (opt_.sorted) {
            std::sort(order_.begin(), order_.end(),
                      [&](int a, int b) { return hostId_[a] < hostId_[b]; });
            s.sort = Ms(start);
        }
        int layer = 0;
        auto begin = Clock::now();
        for (const auto& g : groups_) {
            Submit(g, layer, s);
            const auto submitted = Clock::now();
            const double waitCpu0 = CpuMs();
            Drain(s);
            const double waitCpu1 = CpuMs();
            const auto drained = Clock::now();
            s.wait += std::chrono::duration<double, std::milli>(drained - submitted).count();
            s.waitCpu += waitCpu1 - waitCpu0;
            s.layerMs[layer++] = std::chrono::duration<double, std::milli>(drained - begin).count();
            begin = drained;
        }
        s.wall = Ms(start);
        s.cpu = CpuMs() - cpu;
#ifdef SWEEP_DAVID
        s.sends = ock::mf::davidSends;
        s.polls = ock::mf::davidQueries;
        s.descriptors = s.sends;
        s.send = ock::mf::davidSendMs;
        s.calls = ock::mf::davidCalls;
        s.reports = ock::mf::davidReports;
        s.retries = ock::mf::davidRetries;
        if (queueProbe_ && (s.sends != (prefix_ ? size_t(prefix_) : s.ios) ||
                            (cqe_ && s.reports != expectedReports_))) {
            throw std::runtime_error("David SQE/CQE count mismatch");
        }
        if (!s.sends || !s.polls) { throw std::runtime_error("no David submissions or queries"); }
#elif defined(SWEEP_HAL)
        if (ubPool_) {
            s.cpu += static_cast<double>(ubPool_->workerCpuNs.load(std::memory_order_relaxed)) *
                     1e-6;
        }
        s.convert =
            static_cast<double>(mooncake::convertNs.load(std::memory_order_relaxed)) * 1e-6;
        s.send = static_cast<double>(mooncake::sendNs.load(std::memory_order_relaxed)) * 1e-6;
        s.capacity =
            static_cast<double>(mooncake::capacityNs.load(std::memory_order_relaxed)) * 1e-6;
        s.descriptors = mooncake::totalWqes.load(std::memory_order_relaxed);
        s.calls = mooncake::doorbells.load(std::memory_order_relaxed);
        s.reports = ubCqe_ ? mooncake::cqeReports.load(std::memory_order_relaxed) : 0U;
        s.converts = mooncake::conversions.load(std::memory_order_relaxed);
        s.sends = s.calls;
        if (!s.sends || !s.converts) { throw std::runtime_error("no hardware submission"); }
#endif
        return s;
    }

public:
    explicit Sweep(const Options& o)
        : Glm53Layout(o.blocks, o.engine == "packed"),
          opt_(o),
          order_(o.blocks),
          dst_(o.blocks * kIO)
    {
        MakeGroups();
    }

    void Run(Byte* imported = nullptr, uint32_t key = 1)
    {
        if (queueProbe_) {
            const bool modeOk = timingV4_ ? (opt_.mode == "whole" || opt_.mode == "layer")
                                          : (opt_.mode == "whole");
            if (!window_ || !strict_ || !modeOk || opt_.sorted || blocks_ != 512 ||
                opt_.mem != "2m-both") { throw std::invalid_argument("invalid queue probe"); }
            std::printf("queue_probe=%s\n", std::getenv("GLM53_QUEUE"));
        }
        if (timingV4_) {
            std::printf("v4_config mode=%s per_block=%d engine=%s\n", opt_.mode.c_str(),
                        int(perBlock_), opt_.engine.c_str());
        }
        const auto start = Clock::now();
#ifdef SWEEP_KERNEL
        aclrtHostMemMapCapability cap = ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED;
        ACL_CHECK(aclrtHostMemMapCapabilities(opt_.device, ACL_RT_HAC_TYPE_AIV, &cap));
        std::printf("AIV_map_supported=%d\n", int(cap));
        if (cap != ACL_RT_HOST_MEM_MAP_SUPPORTED) {
            throw std::runtime_error("AIV mapping unsupported");
        }
#endif
        if (imported) {
            // The peer mapping is device-only. CPU verification uses an independent pattern.
            reference_.resize(size_t(blocks_) * kStride);
            host_ = reference_.data();
            source_ = imported;
        } else {
            const bool alias = opt_.engine == "direct" || opt_.engine == "david";
            region_.Allocate(opt_.mem, opt_.device, opt_.node, blocks_, alias);
            host_ = region_.ptr;
            source_ = alias ? static_cast<Byte*>(region_.alias) : host_;
        }
        ACL_CHECK(aclrtMalloc(&output_, size_t(blocks_) * kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
#ifdef SWEEP_DAVID
        if (davidQueues_ < 1U || davidQueues_ > 8U || (davidQueues_ > 1U && (!queueProbe_ || prefix_))) {
            throw std::invalid_argument("invalid David queues");
        }
        if (prefix_ && (!queueProbe_ || prefix_ < 1 || prefix_ > 2049 || prefix_ > blocks_ * kIO)) {
            throw std::invalid_argument("invalid David prefix");
        }
        MfHal::LoadStream();
        if (davidRtSq_) { MfHal::LoadRuntimeStream(); }
        sdmas_.reserve(davidQueues_);
        activeSdma_.assign(davidQueues_, false);
        expectedTasksPerSq_.resize(davidQueues_);
        const uint32_t logicDev = LogicDevice(opt_.device);
        for (size_t q = 0; q < davidQueues_; ++q) {
            auto stm = std::make_unique<ock::mf::HybmStream>(logicDev, 0, 0);
            ACL_CHECK(davidRtSq_ ? stm->InitializeRuntime() : stm->Initialize());
            if (queueProbe_) {
                stm->ConfigureProbe(std::stoi(std::getenv("GLM53_QUEUE")), cqe_, trace_,
                                    davidRetry_, davidHeadUpd_);
            }
            sdmas_.push_back(std::move(stm));
        }
        std::printf(
            "david_sdma=1 stream_id=%u sqe_type=%u rt_sq=%d retry=%d head_update=%u queues=%zu nb_poll=%d\n",
            sdmas_[0]->GetId(), unsigned(ock::mf::RT_STARS_SQE_TYPE_SDMA), int(davidRtSq_),
            int(davidRetry_), davidHeadUpd_, davidQueues_, int(davidNbPoll_));
#elif defined(SWEEP_HAL)
        if (ubThreads_ < 1U || ubThreads_ > 8U) { throw std::invalid_argument("invalid UB threads"); }
        if (ubThreads_ > 1U) {
            const auto cpus = ParseCsvInts(std::getenv("GLM53_UB_CPUS"));
            if (cpus.size() < ubThreads_) {
                throw std::invalid_argument("GLM53_UB_CPUS must provide at least GLM53_UB_THREADS CPUs");
            }
            PinCurrentThread(cpus[0]);
            std::vector<int> workerCpus(cpus.begin() + 1, cpus.begin() + ubThreads_);
            ubPool_ = std::make_unique<UbWorkerPool>(workerCpus);
        }
        std::printf("ub_config threads=%zu cqe=%d main_cpu=%d\n", ubThreads_, int(ubCqe_),
                    sched_getcpu());
        if (!hal_.IsEnabledForCurrentSoc() || !hal_.Initialize(opt_.device, 30000)) {
            throw std::runtime_error("HAL unavailable: check Ascend950, symbols and UB link");
        }
        if (!windowIO_ || windowIO_ > size_t(blocks_) * kIO) { throw std::invalid_argument("window"); }
        ops_.reserve(blocks_ * kIO);
#else
        for (int j = 0; j < opt_.streams; ++j) { ACL_CHECK(aclrtCreateStream(&streams_[j])); }
        if (perBlock_) {
            events_.resize(size_t(blocks_), nullptr);
            for (int p = 0; p < blocks_; ++p) { ACL_CHECK(aclrtCreateEvent(&events_[p])); }
        }
#ifdef SWEEP_KERNEL
        SetUpTables();
#endif
#endif
        std::printf("setup_ms=%.6f\n", Ms(start));
        std::printf("preflight blocks=%d window=%d strict=%d trace=%d\n", blocks_,
                    window_, strict_, trace_);
        Seed(key);
        [[maybe_unused]] const auto preflight = Round(53);
#ifdef SWEEP_DAVID
        if (prefix_) {
            Verify(prefix_);
            std::printf("prefix_verified=%d calls=%zu drains=%zu reports=%zu\n",
                        prefix_, preflight.calls, preflight.drains, preflight.reports);
            return;
        }
#endif
        auto verifyRound = [&] {
            try {
                Verify();
            } catch (const std::exception&) {
#ifdef SWEEP_HAL
                // No new submissions. A late match remains a failed case.
                if (trace_ || queueProbe_) {
                    usleep(100000);
                    try {
                        Verify();
                        std::fprintf(stderr, "ub_delayed_match=1 after_ms=100\n");
                    } catch (const std::exception&) {
                        std::fprintf(stderr, "ub_delayed_match=0 after_ms=100\n");
                    }
                }
#endif
                throw;
            }
        };
        verifyRound();
        std::printf("preflight=ok\n");
        for (int i = 0; i < opt_.warmup; ++i) {
            if (queueProbe_) { Seed(key + 100 + i); }
            Round(100u + i);
            if (strict_) { verifyRound(); }
        }
        Seed(imported ? key : key + 1);
        std::vector<Sample> samples(opt_.rounds);
        for (int i = 0; i < opt_.rounds; ++i) {
            if (trace_) { std::printf("formal=%d\n", i); }
            if (strict_ && !imported) { Seed(key + 2 + i); }
            samples[i] = Round(1000003u * opt_.repeat + i);
            if (strict_ || i + 1 == opt_.rounds) { verifyRound(); }
        }
        for (int i = 0; i < opt_.rounds; ++i) {
            const auto& s = samples[i];
            if (queueProbe_) {
                std::printf("queue_sample=%d,%.9f,%.9f,%.9f,%.9f,%zu,%zu,%zu,%zu\n",
                            i, s.convert, s.send, s.capacity, s.inner, s.descriptors, s.calls,
                            s.drains, s.reports);
#ifdef SWEEP_DAVID
                std::printf("david_retries=%d,%zu\n", i, s.retries);
#endif
            }
            if (timingV4_) {
                const double totalWaitWall = s.wait + s.inner;
                const double submitWall = s.wall - totalWaitWall;
                const double totalWaitCpu = s.waitCpu + s.innerCpu;
                const double submitCpu = s.cpu - totalWaitCpu;
                const size_t queries =
#ifdef SWEEP_DAVID
                    s.polls;
#else
                    s.eventQueries;
#endif
                std::printf(
                    "timing_v4=%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%zu,%zu,%zu,%.9f,%.9f\n",
                    i, s.wall, submitWall, totalWaitWall, submitCpu, totalWaitCpu, s.cpu,
                    s.records, queries, s.eventSyncs, s.inner, s.innerCpu);
            }
            if (opt_.mode == "layer") {
                for (int l = 0; l < kLayers; ++l) {
                    std::printf("layer_ms=%d,%d,%d,%.9f\n", i, l, groups_[l].count, s.layerMs[l]);
                }
            }
            std::printf(
                "sample=%d,%.9f,%.9f,%.9f,%.9f,%.9f,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d\n",
                i, s.wall, s.wall - s.wait, s.wait, s.cpu, s.sort, s.bytes, s.ios, s.copies,
                s.launches, s.uploads, s.syncs, s.converts, s.sends, s.queues, s.polls,
                sched_getcpu());
        }
        std::printf("verified=%s\n", opt_.engine.c_str());
    }

    ~Sweep()
    {
#ifdef SWEEP_DAVID
        sdmas_.clear();
#elif defined(SWEEP_HAL)
        ubPool_.reset();
        hal_.Finalize();
#endif
        for (auto ev : events_) {
            if (ev) { aclrtDestroyEvent(ev); }
        }
        for (auto stream : streams_) {
            if (stream) {
                aclrtSynchronizeStream(stream);
                aclrtDestroyStream(stream);
            }
        }
        if (tables_) { aclrtFree(tables_); }
        if (targets_) { aclrtFreeHost(targets_); }
        if (output_) { aclrtFree(output_); }
    }
};
}  // namespace

#ifdef SWEEP_PEER
#include "glm53_peer.h"
#else
int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc != 13) { throw std::invalid_argument("use run_glm53_sweep.py"); }
        Options o{std::stoi(argv[1]),
                  std::stoi(argv[2]),
                  std::stoi(argv[3]),
                  std::stoi(argv[4]),
                  std::stoi(argv[5]),
                  std::stoi(argv[6]),
                  argv[7],
                  argv[8],
                  argv[9],
                  std::stoi(argv[10]),
                  std::stoi(argv[11]),
                  std::stoi(argv[12])};
        if (o.blocks < 1 || o.blocks > 512 || o.rounds < 1 || o.warmup < 0 ||
            (o.mode != "whole" && o.mode != "layer") || o.device < 0 || o.node < 0 ||
            (o.sorted != 0 && o.sorted != 1)) {
            throw std::invalid_argument("bad sweep configuration");
        }
#ifdef SWEEP_DAVID
        if (o.engine != "david" || o.streams || o.sorted || o.dim) {
            throw std::invalid_argument("David SDMA");
        }
#elif defined(SWEEP_HAL)
        if (o.engine != "hal" || o.streams || o.sorted || o.dim) {
            throw std::invalid_argument("HAL");
        }
#else
        if ((o.streams != 1 && o.streams != 4) || o.blocks % o.streams) {
            throw std::invalid_argument("invalid stream partition");
        }
#ifdef SWEEP_KERNEL
        if (o.engine != "direct" || o.dim < 1 || o.dim > 48) {
            throw std::invalid_argument("kernel");
        }
#else
        if ((o.engine != "native" && !(o.engine == "packed" && o.mode == "whole")) || o.dim) {
            throw std::invalid_argument("DMA");
        }
#endif
#endif
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(o.device));
        {
            Sweep bench(o);
            bench.Run();
        }
        ACL_CHECK(aclrtResetDevice(o.device));
        ACL_CHECK(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nsweep failed: %s\n", e.what());
        return 1;
    }
}
#endif
