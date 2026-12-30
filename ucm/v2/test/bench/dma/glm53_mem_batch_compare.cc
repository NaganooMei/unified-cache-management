// SPDX-License-Identifier: Apache-2.0
// Controlled GLM-5.3 whole-block H2D comparison across three host memory modes
// (aclrtMallocHost, mmap + RegisterV2(PINNED), mmap + RegisterV2(PINNED|MAPPED))
// and seven transfer schemes (native, packed H2D, Triton scatter, and four
// BatchV2 granularities). The direct probe additionally shares one allocation
// between native copies and mapped Host reads. See GLM53_DIRECT_H2D.md.
#include "glm53_layout.h"

#ifdef GLM53_DIRECT_H2D
extern "C" void LaunchHostDirect(void* stream, uint8_t* sources, uint8_t* targets, uint32_t count);
#endif

namespace {
using Prepare = int (*)(const uint64_t*, uint64_t*);
using Launch = int (*)(int);

enum Scheme {
    Native4s = 1,
    PackedH2D4s = 2,
    Triton4s = 3,
    Batch1Blk4s = 4,
    Batch128Blk4s = 5,
    Batch1Blk1s = 6,
    Batch512Blk1s = 7,
    DirectPair4s = 8, // private to the standalone Ascend C probe
};

enum HostMemMode {
    MallocHost = 0,
    MmapRegisterPinned = 1,
    MmapRegisterPinnedMapped = 2,
    MmapRegisterMapped = 3,
};

// Flat C ABI shared with run_glm53_mem_batch_compare.py.
// No per-API timing is performed inside the timed round to avoid perturbation.
struct Sample {
    double wallMs;
    double submitMs;
    double waitMs;
    double cpuMs;
    uint64_t bytes;
    uint64_t ios;
    uint64_t h2dCalls;
    uint64_t kernelCalls;
    uint64_t dstUploadCalls;
    uint64_t streamSyncCalls;
    int32_t submitCpu;
    int32_t reserved;
};

class CompareBench : private Glm53Layout {
    const Scheme scheme_;
    const HostMemMode memMode_;
    const int lanes_;
    const bool isBatch_;
    const bool isBatchPerBlock_;
    const bool isTriton_;
    Launch launch_;

    std::array<aclrtStream, kMaxLanes> streams_{};
    std::array<void*, kMaxLanes> stage_{};

    // Pre-allocated flat arrays for dynamic per-round address construction.
    std::vector<void*> nativeDst_;
    std::vector<void*> batchSrc_;
    std::vector<void*> batchDst_;
    std::vector<size_t> batchSizes_;
    std::vector<size_t> batchLimits_;
    aclrtMemcpyBatchAttr batchAttr_{};
    size_t batchFirst_{0};

    size_t hostBytes_{0};
    bool registered_{false};
    uint64_t* hostTable_{nullptr};
    uint64_t deviceTable_{0};
    void* directTables_{nullptr};

    void BuildDynamicAddresses(bool direct)
    {
        if (isPacked_) {
            for (int b = 0; b < blocks_; ++b) { nativeDst_[b] = PackedOutput(dstId_[b]); }
            return;
        }
        if (isTriton_ || direct) {
            const int perLane = blocks_ / lanes_;
            for (int b = 0; b < blocks_; ++b) {
                const size_t row = static_cast<size_t>(b % lanes_) * perLane + (b / lanes_);
                for (int i = 0; i < kIO; ++i) {
                    hostTable_[row * kIO + i] =
                        reinterpret_cast<uint64_t>(DisjointOutput(tensors_[i], dstId_[b]));
                }
            }
            return;
        }
        if (isBatch_) {
            const int perLane = blocks_ / lanes_;
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                const int local = b / lanes_;
                const size_t base = (static_cast<size_t>(lane) * perLane + local) * kIO;
                Byte* srcBlock = Input(b);
                for (int i = 0; i < kIO; ++i) {
                    const auto& t = tensors_[i];
                    batchSrc_[base + i] = srcBlock + t.packed;
                    batchDst_[base + i] = DisjointOutput(t, dstId_[b]);
                    batchSizes_[base + i] = t.bytes;
                    batchLimits_[base + i] = t.bytes;
                }
            }
            return;
        }
        // Native 4-stream per-tensor H2D
        for (int b = 0; b < blocks_; ++b) {
            for (int i = 0; i < kIO; ++i) {
                nativeDst_[static_cast<size_t>(b) * kIO + i] =
                    DisjointOutput(tensors_[i], dstId_[b]);
            }
        }
    }

    void SubmitRound(Sample& s, bool direct)
    {
        BuildDynamicAddresses(direct);
        if (isPacked_) {
            for (int b = 0; b < blocks_; ++b) {
                aclrtStream stream = streams_[b % lanes_];
                ACL_CHECK(aclrtMemcpyAsync(nativeDst_[b], kPayload, Input(b), kPayload,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.h2dCalls;
                s.bytes += kPayload;
                s.ios += kIO;
            }
            return;
        }
        if (isTriton_ || direct) {
            const size_t perLaneEntries = static_cast<size_t>(blocks_ / lanes_) * kIO;
            const size_t perLaneBytes = perLaneEntries * sizeof(uint64_t);
            for (int j = 0; j < lanes_; ++j) {
                ACL_CHECK(aclrtMemcpyAsync(
                    reinterpret_cast<void*>(deviceTable_ + j * perLaneBytes), perLaneBytes,
                    hostTable_ + j * perLaneEntries, perLaneBytes, ACL_MEMCPY_HOST_TO_DEVICE,
                    streams_[j]));
                ++s.dstUploadCalls;
            }
#ifdef GLM53_DIRECT_H2D
            if (direct) {
                // The four uploads above carry destination addresses only.
                // All payload reads use mapped Host aliases in the kernel.
                for (int lane = 0; lane < lanes_; ++lane) {
                    auto* src = static_cast<Byte*>(directTables_) + 2 * lane * perLaneBytes;
                    auto* dst = reinterpret_cast<Byte*>(deviceTable_) + lane * perLaneBytes;
                    LaunchHostDirect(streams_[lane], src, dst, perLaneEntries);
                    ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
                    ++s.kernelCalls;
                    s.bytes += static_cast<size_t>(blocks_ / lanes_) * kPayload;
                    s.ios += perLaneEntries;
                }
                return;
            }
#endif
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                aclrtStream stream = streams_[lane];
                ACL_CHECK(aclrtMemcpyAsync(stage_[lane], kPayload, Input(b), kPayload,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.h2dCalls;
                s.bytes += kPayload;
                s.ios += kIO;
                if (launch_(b)) { throw std::runtime_error("Triton scatter launch failed"); }
                ++s.kernelCalls;
            }
            return;
        }
        if (isBatch_) {
            const int perLane = blocks_ / lanes_;
            if (isBatchPerBlock_) {
                // Schemes 4 (4 streams) & 6 (1 stream): 1 BatchV2 call per block (120 IOs each).
                for (int b = 0; b < blocks_; ++b) {
                    const int lane = b % lanes_;
                    const int local = b / lanes_;
                    const size_t off = (static_cast<size_t>(lane) * perLane + local) * kIO;
                    ACL_CHECK(aclrtMemcpyBatchAsyncV2(
                        batchDst_.data() + off, batchLimits_.data() + off, batchSrc_.data() + off,
                        batchSizes_.data() + off, kIO, &batchAttr_, &batchFirst_, 1,
                        streams_[lane]));
                    ++s.h2dCalls;
                    s.ios += kIO;
                    s.bytes += kPayload;
                }
            } else {
                // Schemes 5 (4 streams: 128 blocks/call) & 7 (1 stream: 512 blocks/call).
                const size_t count = static_cast<size_t>(perLane) * kIO;
                for (int j = 0; j < lanes_; ++j) {
                    const size_t off = static_cast<size_t>(j) * count;
                    ACL_CHECK(aclrtMemcpyBatchAsyncV2(
                        batchDst_.data() + off, batchLimits_.data() + off, batchSrc_.data() + off,
                        batchSizes_.data() + off, count, &batchAttr_, &batchFirst_, 1,
                        streams_[j]));
                    ++s.h2dCalls;
                    s.ios += count;
                    s.bytes += static_cast<size_t>(perLane) * kPayload;
                }
            }
            return;
        }
        // Scheme 1: Native 4-stream per-tensor H2D
        for (int b = 0; b < blocks_; ++b) {
            aclrtStream stream = streams_[b % lanes_];
            Byte* srcBlock = Input(b);
            for (int i = 0; i < kIO; ++i) {
                const auto& t = tensors_[i];
                ACL_CHECK(aclrtMemcpyAsync(nativeDst_[static_cast<size_t>(b) * kIO + i], t.bytes,
                                           srcBlock + t.packed, t.bytes, ACL_MEMCPY_HOST_TO_DEVICE,
                                           stream));
                ++s.h2dCalls;
                ++s.ios;
                s.bytes += t.bytes;
            }
        }
    }

    void DrainRound(Sample& s)
    {
        for (int j = 0; j < lanes_; ++j) {
            ACL_CHECK(aclrtSynchronizeStream(streams_[j]));
            ++s.streamSyncCalls;
        }
    }

public:
    using Glm53Layout::Seed;
    using Glm53Layout::Verify;

    CompareBench(Scheme scheme, HostMemMode memMode, int blocks, Launch launch)
        : Glm53Layout(blocks, scheme == PackedH2D4s),
          scheme_(scheme),
          memMode_(memMode),
          lanes_((scheme == Batch1Blk1s || scheme == Batch512Blk1s) ? 1 : kMaxLanes),
          isBatch_(scheme >= Batch1Blk4s && scheme <= Batch512Blk1s),
          isBatchPerBlock_(scheme == Batch1Blk4s || scheme == Batch1Blk1s),
          isTriton_(scheme == Triton4s),
          launch_(launch)
    {
        if (isPacked_) {
            nativeDst_.resize(blocks_);
        } else if (scheme_ == Native4s || scheme_ == DirectPair4s) {
            nativeDst_.resize(static_cast<size_t>(blocks_) * kIO);
        } else if (isBatch_) {
            const size_t total = static_cast<size_t>(blocks_) * kIO;
            batchSrc_.resize(total);
            batchDst_.resize(total);
            batchSizes_.resize(total);
            batchLimits_.resize(total);
        }
    }

    ~CompareBench()
    {
        for (int j = 0; j < lanes_; ++j) {
            if (streams_[j]) { aclrtSynchronizeStream(streams_[j]); }
        }
        for (int j = 0; j < lanes_; ++j) {
            if (stage_[j]) { aclrtFree(stage_[j]); }
        }
        if (directTables_) { aclrtFree(directTables_); }
        if (output_) { aclrtFree(output_); }
        if (registered_) { aclrtHostUnregister(host_); }
        if (memMode_ == MallocHost) {
            if (host_) { aclrtFreeHost(host_); }
        } else {
            if (host_) { munmap(host_, hostBytes_); }
        }
        if (!isTriton_) {
            for (int j = 0; j < lanes_; ++j) {
                if (streams_[j]) { aclrtDestroyStream(streams_[j]); }
            }
        }
    }

    void Setup(int device, aclrtStream* external, Prepare prepare)
    {
        const size_t dataBytes = static_cast<size_t>(blocks_) * kStride;
        const bool directPair = scheme_ == DirectPair4s;
        const size_t tableBytes = (isTriton_ || directPair) ? sizeof(uint64_t) * kIO * blocks_ : 0;
        hostBytes_ = (dataBytes + tableBytes + 4095) & ~size_t(4095);

        if (memMode_ == MallocHost) {
            void* raw = nullptr;
            ACL_CHECK(aclrtMallocHost(&raw, hostBytes_));
            host_ = static_cast<Byte*>(raw);
            std::memset(host_, 0, hostBytes_);
            ReportHostNumaMaps(host_, hostBytes_, "aclrtMallocHost");
        } else {
            void* region = mmap(nullptr, hostBytes_, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_ANONYMOUS, -1, 0);
            if (region == MAP_FAILED) { throw std::runtime_error("mmap failed"); }
            host_ = static_cast<Byte*>(region);
            std::memset(host_, 0, hostBytes_);
            uint32_t regFlags = ACL_HOST_REG_PINNED;
            const char* regTag = "mmap+RegisterV2(PINNED)";
            if (memMode_ == MmapRegisterPinnedMapped) {
                regFlags |= ACL_HOST_REG_MAPPED;
                regTag = "mmap+RegisterV2(PINNED|MAPPED)";
            } else if (memMode_ == MmapRegisterMapped) {
                regFlags = ACL_HOST_REG_MAPPED;
                regTag = "mmap+RegisterV2(MAPPED)";
            }
            ACL_CHECK(aclrtHostRegisterV2(host_, hostBytes_, regFlags));
            registered_ = true;
            ReportHostNumaMaps(host_, hostBytes_, regTag);
        }

        ACL_CHECK(aclrtMalloc(&output_, static_cast<size_t>(blocks_) * kPayload,
                              ACL_MEM_MALLOC_HUGE_FIRST));

        if (isBatch_) {
            batchAttr_.srcLoc = aclrtMemLocation{0, ACL_MEM_LOCATION_TYPE_HOST};
            batchAttr_.dstLoc =
                aclrtMemLocation{static_cast<uint32_t>(device), ACL_MEM_LOCATION_TYPE_DEVICE};
        }

        for (int j = 0; j < lanes_; ++j) {
            if (external) {
                streams_[j] = external[j];
            } else {
                ACL_CHECK(aclrtCreateStream(&streams_[j]));
            }
            if (isTriton_) {
                ACL_CHECK(aclrtMalloc(&stage_[j], kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }

        if (directPair) {
            void* alias = nullptr;
            ACL_CHECK(aclrtHostGetDevicePointer(host_, &alias, 0));
            if (!alias) { throw std::runtime_error("null Host mapping"); }
            hostTable_ = reinterpret_cast<uint64_t*>(host_ + dataBytes);
            // Match BuildDynamicAddresses: [lane][local block][tensor].
            std::vector<uint64_t> sources;
            sources.reserve(2 * static_cast<size_t>(blocks_) * kIO);
            for (int lane = 0; lane < lanes_; ++lane) {
                for (int b = lane; b < blocks_; b += lanes_) {
                    const auto base = reinterpret_cast<uint64_t>(alias) +
                                      static_cast<size_t>(hostId_[b]) * kStride;
                    for (const auto& t : tensors_) {
                        sources.push_back(base + t.packed);
                        sources.push_back(t.bytes);
                    }
                }
            }
            // Two uint64_t per source (alias, bytes), then one per destination.
            ACL_CHECK(aclrtMalloc(&directTables_, 3 * tableBytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMemcpy(directTables_, 2 * tableBytes, sources.data(),
                                  2 * tableBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            deviceTable_ = reinterpret_cast<uint64_t>(directTables_) + 2 * tableBytes;
        } else if (isTriton_) {
            hostTable_ = reinterpret_cast<uint64_t*>(host_ + dataBytes);
            std::array<uint64_t, kMaxLanes * kIO> sources{};
            for (int j = 0; j < lanes_; ++j) {
                for (int i = 0; i < kIO; ++i) {
                    sources[j * kIO + i] =
                        reinterpret_cast<uint64_t>(stage_[j]) + tensors_[i].packed;
                }
            }
            if (prepare(sources.data(), &deviceTable_) || !deviceTable_) {
                throw std::runtime_error("Triton preparation failed");
            }
        }
    }

    Sample Round(unsigned seed, bool direct = false)
    {
        std::iota(dstId_.begin(), dstId_.end(), 0);
        std::shuffle(dstId_.begin(), dstId_.end(), std::mt19937(seed));

        Sample s{};
        s.submitCpu = sched_getcpu();
        const double cpuStart = CpuMs();
        const auto tBegin = Clock::now();
        SubmitRound(s, direct);
        const auto tSubmitted = Clock::now();
        DrainRound(s);
        const auto tEnd = Clock::now();
        s.cpuMs = CpuMs() - cpuStart;
        s.submitMs = std::chrono::duration<double, std::milli>(tSubmitted - tBegin).count();
        s.waitMs = std::chrono::duration<double, std::milli>(tEnd - tSubmitted).count();
        s.wallMs = std::chrono::duration<double, std::milli>(tEnd - tBegin).count();
        return s;
    }
};

}  // namespace

#ifdef GLM53_DIRECT_H2D
int main(int argc, char** argv)
{
    try {
        if (argc != 6) { throw std::invalid_argument("expected device blocks warmup rounds repeat"); }
        const int device = std::stoi(argv[1]), blocks = std::stoi(argv[2]);
        const int warmup = std::stoi(argv[3]), rounds = std::stoi(argv[4]), repeat = std::stoi(argv[5]);
        if (device < 0 || blocks < 4 || blocks > 512 || blocks % 4 || warmup < 0 ||
            rounds < 1 || repeat < 0) {
            throw std::invalid_argument("invalid direct pair arguments");
        }
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device));
        aclrtHostMemMapCapability cap = ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED;
        const auto rc = aclrtHostMemMapCapabilities(device, ACL_RT_HAC_TYPE_AIV, &cap);
        std::printf("device=%d AIV_map_rc=%d AIV_map_supported=%d\n", device, rc, int(cap));
        std::fflush(stdout);
        ACL_CHECK(rc);
        if (cap != ACL_RT_HOST_MEM_MAP_SUPPORTED) {
            throw std::runtime_error("AIV Host mapping unsupported");
        }
        {
            CompareBench bench(DirectPair4s, MmapRegisterMapped, blocks, nullptr);
            bench.Setup(device, nullptr, nullptr);
            for (int pass = 0; pass < 2; ++pass) {
                const bool direct = (repeat + pass) % 2 != 0;
                const char* name = direct ? "ascendc-direct" : "native";
                std::printf("start=%s blocks=%d repeat=%d\n", name, blocks, repeat);
                std::fflush(stdout);
                bench.Seed(1);
                bench.Round(53, direct);
                bench.Verify();
                for (int i = 0; i < warmup; ++i) { bench.Round(100u + i, direct); }
                bench.Seed(2);
                std::vector<Sample> samples(rounds);
                for (int r = 0; r < rounds; ++r) {
                    samples[r] = bench.Round(1000003u * repeat + r, direct);
                }
                bench.Verify();
                std::printf("verified=%s\n", name);
                for (int r = 0; r < rounds; ++r) {
                    const auto& s = samples[r];
                    std::printf("sample=%s,%d,%.9f,%.9f,%.9f,%.9f,%zu,%zu,%zu,%zu,%zu,%zu,%d\n",
                                name, r, s.wallMs, s.submitMs, s.waitMs, s.cpuMs,
                                size_t(s.bytes), size_t(s.ios), size_t(s.h2dCalls),
                                size_t(s.kernelCalls), size_t(s.dstUploadCalls),
                                size_t(s.streamSyncCalls), s.submitCpu);
                }
                std::fflush(stdout);
            }
        }
        ACL_CHECK(aclrtResetDevice(device));
        ACL_CHECK(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "direct probe failed: %s\n", e.what());
        return 1;
    }
}
#else
extern "C" int RunCompare(int device, int schemeId, int memModeId, int blocks, int warmup,
                          int rounds, int repeat, aclrtStream* external, Prepare prepare,
                          Launch launch, Sample* samples)
{
    try {
        if (schemeId < Native4s || schemeId > Batch512Blk1s || memModeId < MallocHost ||
            memModeId > MmapRegisterPinnedMapped || blocks < 4 || blocks > 512 ||
            blocks % 4 != 0 || rounds < 1 || warmup < 0 || !samples ||
            (schemeId == Triton4s ? (!external || !prepare || !launch)
                                  : (external || prepare || launch))) {
            throw std::invalid_argument("invalid RunCompare arguments");
        }
        if (!external) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            CompareBench bench(static_cast<Scheme>(schemeId), static_cast<HostMemMode>(memModeId),
                               blocks, launch);
            bench.Setup(device, external, prepare);

            // Verify once before warmup (also absorbs first Triton JIT compile).
            bench.Seed(1);
            bench.Round(53);
            bench.Verify();

            // Warmup rounds (outside timing).
            for (int i = 0; i < warmup; ++i) { bench.Round(100u + static_cast<unsigned>(i)); }

            // Re-seed before timed rounds to prevent stale HBM values masking a copy bug.
            bench.Seed(2);
            for (int r = 0; r < rounds; ++r) {
                samples[r] = bench.Round(1000003u * static_cast<unsigned>(repeat) +
                                         static_cast<unsigned>(r));
            }
            bench.Verify();
        }
        if (!external) {
            ACL_CHECK(aclrtResetDevice(device));
            ACL_CHECK(aclFinalize());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "compare benchmark scheme=%d mem=%d failed: %s\n", schemeId,
                     memModeId, e.what());
        std::fflush(stderr);
        return 1;
    }
}
#endif
