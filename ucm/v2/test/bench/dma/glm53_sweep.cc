// SPDX-License-Identifier: Apache-2.0
// Standalone A5 H2D microbenchmarks. See GLM53_SWEEP.md.
#include "glm53_sweep_host.h"

#ifdef SWEEP_DAVID
#include "third_party/memfabric/david.h"
#elif defined(SWEEP_HAL)
#include "third_party/mooncake/ubdma_copy.h"
namespace mooncake {
extern thread_local size_t conversions, doorbells;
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
    double wall = 0, wait = 0, cpu = 0, sort = 0;
    size_t bytes = 0, ios = 0, copies = 0, launches = 0, uploads = 0, syncs = 0;
    size_t converts = 0, sends = 0, queues = 0, polls = 0;
};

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
    std::vector<void*> dst_;
#ifdef SWEEP_DAVID
    // One internal HybmStream per submitting thread, as in MemFabric.
    std::unique_ptr<ock::mf::HybmStream> sdma_;

    void SubmitDavidGroup(const Group& g, Sample& s)
    {
        auto* base = static_cast<Byte*>(region_.alias);
        uintptr_t src = 0, dst = 0;
        size_t len = 0;
        auto flush = [&] {
            if (len) {
                ACL_CHECK(ock::mf::SubmitDavid(sdma_.get(), reinterpret_cast<void*>(dst),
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
                    auto base = reinterpret_cast<uint64_t>(region_.alias) +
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

    void Submit(const Group& g, Sample& s)
    {
        [[maybe_unused]] const int lanes = opt_.streams;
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
        tickets_.clear();
        // Empty TaskRunner selects upstream's single caller, multiple hardware queues.
        auto rc = hal_.Submit(true, ops_, {}, tickets_);
        if (rc == UbDmaSubmitResult::kFallbackAcl) {
            throw std::runtime_error("HAL requested ACL fallback (not executed)");
        }
        if (rc != UbDmaSubmitResult::kSubmitted || tickets_.empty()) {
            throw std::runtime_error("HAL submit failed");
        }
        s.queues = std::max(s.queues, tickets_.size());
#elif defined(SWEEP_KERNEL)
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
#else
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
            for (int p = 0; p < blocks_; ++p) {
                auto* in = Input(order_[p]);
                for (int j = 0; j < g.count; ++j) {
                    const auto& t = tensors_[g.first + j];
                    ACL_CHECK(aclrtMemcpyAsync(dst_[p * g.count + j], t.bytes, in + t.packed,
                                               t.bytes, ACL_MEMCPY_HOST_TO_DEVICE,
                                               streams_[p % lanes]));
                    ++s.copies;
                }
            }
        }
#endif
        s.ios += blocks_ * g.count;
        s.bytes += blocks_ * g.bytes;
    }

    void Drain(Sample& s)
    {
#ifdef SWEEP_DAVID
        ACL_CHECK(sdma_->Synchronize());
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
        for (int j = 0; j < opt_.streams; ++j) {
            ACL_CHECK(aclrtSynchronizeStream(streams_[j]));
            ++s.syncs;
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
        ock::mf::davidSends = ock::mf::davidQueries = 0;
#elif defined(SWEEP_HAL)
        mooncake::conversions = mooncake::doorbells = 0;
#endif
        const double cpu = CpuMs();
        const auto start = Clock::now();
        if (opt_.sorted) {
            std::sort(order_.begin(), order_.end(),
                      [&](int a, int b) { return hostId_[a] < hostId_[b]; });
            s.sort = Ms(start);
        }
        for (const auto& g : groups_) {
            Submit(g, s);
            const auto submitted = Clock::now();
            Drain(s);
            s.wait += Ms(submitted);
        }
        s.wall = Ms(start);
        s.cpu = CpuMs() - cpu;
#ifdef SWEEP_DAVID
        s.sends = ock::mf::davidSends;
        s.polls = ock::mf::davidQueries;
        if (!s.sends || !s.polls) { throw std::runtime_error("no David submissions or queries"); }
#elif defined(SWEEP_HAL)
        s.converts = mooncake::conversions;
        s.sends = mooncake::doorbells;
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

    void Run()
    {
        const auto start = Clock::now();
#ifdef SWEEP_KERNEL
        aclrtHostMemMapCapability cap = ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED;
        ACL_CHECK(aclrtHostMemMapCapabilities(opt_.device, ACL_RT_HAC_TYPE_AIV, &cap));
        std::printf("AIV_map_supported=%d\n", int(cap));
        if (cap != ACL_RT_HOST_MEM_MAP_SUPPORTED) {
            throw std::runtime_error("AIV mapping unsupported");
        }
#endif
        region_.Allocate(opt_.mem, opt_.device, opt_.node, blocks_,
                         opt_.engine == "direct" || opt_.engine == "david");
        host_ = region_.ptr;
        ACL_CHECK(aclrtMalloc(&output_, size_t(blocks_) * kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
#ifdef SWEEP_DAVID
        MfHal::LoadStream();
        sdma_ = std::make_unique<ock::mf::HybmStream>(LogicDevice(opt_.device), 0, 0);
        ACL_CHECK(sdma_->Initialize());
        std::printf("david_sdma=1 stream_id=%u sqe_type=%u\n", sdma_->GetId(),
                    unsigned(ock::mf::RT_STARS_SQE_TYPE_SDMA));
#elif defined(SWEEP_HAL)
        if (!hal_.IsEnabledForCurrentSoc() || !hal_.Initialize(opt_.device, 30000)) {
            throw std::runtime_error("HAL unavailable: check Ascend950, symbols and UB link");
        }
        ops_.reserve(blocks_ * kIO);
#else
        for (int j = 0; j < opt_.streams; ++j) { ACL_CHECK(aclrtCreateStream(&streams_[j])); }
#ifdef SWEEP_KERNEL
        SetUpTables();
#endif
#endif
        std::printf("setup_ms=%.6f\n", Ms(start));
        Seed(1);
        Round(53);
        Verify();
        for (int i = 0; i < opt_.warmup; ++i) { Round(100u + i); }
        Seed(2);
        std::vector<Sample> samples(opt_.rounds);
        for (int i = 0; i < opt_.rounds; ++i) { samples[i] = Round(1000003u * opt_.repeat + i); }
        Verify();
        for (int i = 0; i < opt_.rounds; ++i) {
            const auto& s = samples[i];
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
        sdma_.reset();
#elif defined(SWEEP_HAL)
        hal_.Finalize();
#endif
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
