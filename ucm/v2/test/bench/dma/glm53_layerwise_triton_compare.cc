// SPDX-License-Identifier: Apache-2.0
// GLM-5.3 Layerwise H2D + Triton Scatter granularity benchmark.
// Compares baseline, pure single-block H2D ceiling, and 1/32/128/256/512-block
// Triton Scatter granularities across 78 layers (57 shared direct + 21 full scatter).
// See GLM53_LAYERWISE_TRITON_COMPARE.md.
#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <time.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Byte = unsigned char;
using Prepare = int (*)(const uint64_t*, uint64_t*);
using Launch = int (*)(int);

constexpr int kLayers = 78;
constexpr int kFullLayers = 21;
constexpr int kIO = 120;
constexpr int kMaxLanes = 4;
constexpr size_t kPayload = 6904320;
constexpr size_t kShard = 102400;
constexpr size_t kLayerStride = static_cast<size_t>(kLayers) * kShard;  // 7,987,200 B
constexpr size_t kAttention = 83968;
constexpr size_t kIndex = 16384;
constexpr size_t kScale = 512;
constexpr size_t kFullLayerBytes = kAttention + kIndex + kScale;  // 100,864 B
constexpr size_t kSharedLayerBytes = kAttention;                  // 83,968 B

static_assert(sizeof(void*) == 8, "64-bit pointers required");
static_assert(78 * kAttention + 21 * (kIndex + kScale) == kPayload);
static_assert(21 * kFullLayerBytes + 57 * kSharedLayerBytes == kPayload);

enum Scheme {
    LayerNative4s = 1,       // Baseline: 4 streams, 61,440 per-tensor H2D
    LayerPacked4s = 2,       // Ceiling anchor: 4 streams, 39,936 contiguous 82/98.5 KB H2D
    LayerTriton1Blk4s = 3,   // 4 streams, 57 direct + 21 full: 1 blk/Triton (10,752 launches)
    LayerTriton32Blk4s = 4,  // 4 streams, 57 direct + 21 full: 32 blk/Triton (336 launches)
    LayerTriton128Blk4s = 5, // 4 streams, 57 direct + 21 full: 128 blk/Triton (84 launches)
    LayerTriton256Blk2s = 6, // 2 streams, 57 direct + 21 full: 256 blk/Triton (42 launches)
    LayerTriton512Blk1s = 7, // 1 stream,  57 direct + 21 full: 512 blk/Triton (21 launches)
};

enum HostMemMode {
    MallocHost = 0,
    MmapRegisterPinned = 1,
    MmapRegisterPinnedMapped = 2,
};

void Check(aclError rc, const char* op)
{
    if (rc != ACL_SUCCESS) {
        throw std::runtime_error(std::string(op) + " rc=" + std::to_string(rc));
    }
}
#define ACL_CHECK(op) Check((op), #op)

double CpuMs()
{
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) {
        throw std::runtime_error("clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
    }
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

double DiffMs(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Flat C ABI shared with run_glm53_layerwise_triton_compare.py.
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

struct TensorSpec {
    size_t bytes;
    size_t packed;   // disjoint plane ordering offset
    size_t layered;  // offset inside layerwise block [0, kLayerStride)
    size_t plane;    // device disjoint plane start
};

struct LayerSpec {
    bool full;
    int fullIdx;                // 0..20 for full layers, -1 for shared layers
    int count;                  // 3 for full layer, 1 for shared layer
    std::array<int, 3> slots;   // indices into tensors_ (order: Attn, Index, Scale)
    size_t layerBytes;          // 100,864 or 83,968
    size_t packedPlaneOffset;   // device contiguous layer-packed plane start
};

void ReportHostNumaMaps(const void* base, size_t len, HostMemMode memMode)
{
    const auto start = reinterpret_cast<uintptr_t>(base);
    const auto end = start + len;
    const char* modeName =
        memMode == MallocHost ? "mallochost"
                              : (memMode == MmapRegisterPinned ? "registerv2" : "registerv2_mapped");
    std::printf("host_mem=%s host_base=0x%" PRIxPTR " host_bytes=%zu submit_cpu=%d\n", modeName,
                start, len, sched_getcpu());

    std::vector<uintptr_t> vmaStarts;
    {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long long s = 0;
            unsigned long long e = 0;
            if (std::sscanf(line.c_str(), "%llx-%llx", &s, &e) == 2) {
                if (static_cast<uintptr_t>(e) > start && static_cast<uintptr_t>(s) < end) {
                    vmaStarts.push_back(static_cast<uintptr_t>(s));
                }
            }
        }
    }

    int printed = 0;
    std::ifstream nmaps("/proc/self/numa_maps");
    std::string line;
    while (std::getline(nmaps, line)) {
        unsigned long long addr = 0;
        if (std::sscanf(line.c_str(), "%llx", &addr) != 1) { continue; }
        const auto a = static_cast<uintptr_t>(addr);
        bool match = (a >= start && a < end);
        if (!match) {
            for (uintptr_t vs : vmaStarts) {
                if (a == vs) {
                    match = true;
                    break;
                }
            }
        }
        if (match) {
            std::printf("numa_maps=%s\n", line.c_str());
            ++printed;
        }
    }
    if (printed == 0) {
        std::printf("numa_maps=UNAVAILABLE(vmas=%zu)\n", vmaStarts.size());
    }
    std::fflush(stdout);
}

int LanesForScheme(Scheme s)
{
    if (s == LayerTriton256Blk2s) { return 2; }
    if (s == LayerTriton512Blk1s) { return 1; }
    return 4;
}

class LayerTritonBench {
    const Scheme scheme_;
    const HostMemMode memMode_;
    const int blocks_;
    const int lanes_;
    const int chunkBlocks_;
    const bool isPacked_;
    const bool isTriton_;

    Launch launch_;
    std::array<aclrtStream, kMaxLanes> streams_{};
    std::array<void*, kMaxLanes> stage_{};
    bool ownsStreams_ = false;

    std::vector<TensorSpec> tensors_;
    std::vector<LayerSpec> layers_;
    std::vector<int> hostId_;
    std::vector<int> dstId_;

    Byte* host_ = nullptr;
    size_t hostBytes_ = 0;
    bool registered_ = false;
    void* output_ = nullptr;

    // Shape [kFullLayers][lanes_][perLane][3] for Triton dynamic dst addresses.
    uint64_t* hostTable_ = nullptr;
    uint64_t deviceTable_ = 0;

    void BuildLayout()
    {
        tensors_.clear();
        layers_.clear();
        tensors_.reserve(kIO);
        layers_.reserve(kLayers);

        size_t packedOff = 0;
        size_t layerPackedPlaneOff = 0;
        int fullOrdinal = 0;
        auto addTensor = [&](size_t bytes, size_t layeredOff) {
            tensors_.push_back(
                {bytes, packedOff, layeredOff, packedOff * static_cast<size_t>(blocks_)});
            packedOff += bytes;
            return static_cast<int>(tensors_.size()) - 1;
        };

        for (int l = 0; l < kLayers; ++l) {
            const bool full = (l < 2) || ((l - 2) % 4 == 0);
            const size_t base = static_cast<size_t>(l) * kShard;
            LayerSpec spec{full,
                           full ? fullOrdinal++ : -1,
                           full ? 3 : 1,
                           {-1, -1, -1},
                           full ? kFullLayerBytes : kSharedLayerBytes,
                           layerPackedPlaneOff};
            if (full) {
                spec.slots[1] = addTensor(kIndex, base + kAttention);
                spec.slots[2] = addTensor(kScale, base + kAttention + kIndex);
            }
            spec.slots[0] = addTensor(kAttention, base);
            layerPackedPlaneOff += spec.layerBytes * static_cast<size_t>(blocks_);
            layers_.push_back(spec);
        }
        if (tensors_.size() != kIO || packedOff != kPayload || fullOrdinal != kFullLayers ||
            layerPackedPlaneOff != kPayload * static_cast<size_t>(blocks_)) {
            throw std::logic_error("GLM-5.3 layerwise layout mismatch");
        }
    }

    Byte* Input(int b) const { return host_ + static_cast<size_t>(hostId_[b]) * kLayerStride; }

    Byte* DisjointOutput(const TensorSpec& t, int dstBlockId) const
    {
        return static_cast<Byte*>(output_) + t.plane + static_cast<size_t>(dstBlockId) * t.bytes;
    }

    Byte* LayerPackedOutput(const LayerSpec& ls, int dstBlockId) const
    {
        return static_cast<Byte*>(output_) + ls.packedPlaneOffset +
               static_cast<size_t>(dstBlockId) * ls.layerBytes;
    }

    void AllocateHost(size_t totalBytes)
    {
        hostBytes_ = totalBytes;
        if (memMode_ == MallocHost) {
            void* ptr = nullptr;
            ACL_CHECK(aclrtMallocHost(&ptr, hostBytes_));
            host_ = static_cast<Byte*>(ptr);
            std::memset(host_, 0, hostBytes_);
            return;
        }
        void* p =
            mmap(nullptr, hostBytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("mmap(MAP_SHARED|MAP_ANONYMOUS) failed");
        }
        host_ = static_cast<Byte*>(p);
        std::memset(host_, 0, hostBytes_);
        const uint32_t regFlags =
            memMode_ == MmapRegisterPinned
                ? static_cast<uint32_t>(ACL_HOST_REG_PINNED)
                : static_cast<uint32_t>(ACL_HOST_REG_PINNED | ACL_HOST_REG_MAPPED);
        ACL_CHECK(aclrtHostRegisterV2(host_, hostBytes_, regFlags));
        registered_ = true;
    }

    void ReleaseHost()
    {
        if (!host_) { return; }
        if (memMode_ == MallocHost) {
            (void)aclrtFreeHost(host_);
        } else {
            if (registered_) {
                (void)aclrtHostUnregister(host_);
                registered_ = false;
            }
            (void)munmap(host_, hostBytes_);
        }
        host_ = nullptr;
        hostBytes_ = 0;
    }

    void SubmitLayer(int l, Sample& s)
    {
        const auto& ls = layers_[l];
        const size_t layerBase = static_cast<size_t>(l) * kShard;

        if (isPacked_) {
            for (int b = 0; b < blocks_; ++b) {
                aclrtStream stream = streams_[b % lanes_];
                ACL_CHECK(aclrtMemcpyAsync(LayerPackedOutput(ls, dstId_[b]), ls.layerBytes,
                                           Input(b) + layerBase, ls.layerBytes,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.h2dCalls;
                s.bytes += ls.layerBytes;
                s.ios += static_cast<uint64_t>(ls.count);
            }
            return;
        }

        if (!isTriton_) {
            // Scheme 1: LayerNative4s
            for (int b = 0; b < blocks_; ++b) {
                aclrtStream stream = streams_[b % lanes_];
                Byte* srcBlock = Input(b);
                for (int i = 0; i < ls.count; ++i) {
                    const auto& t = tensors_[ls.slots[i]];
                    ACL_CHECK(aclrtMemcpyAsync(DisjointOutput(t, dstId_[b]), t.bytes,
                                               srcBlock + t.layered, t.bytes,
                                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
                    ++s.h2dCalls;
                    ++s.ios;
                    s.bytes += t.bytes;
                }
            }
            return;
        }

        // Triton schemes (3..7):
        // - 57 shared layers have only 1 Attention tensor (83,968 B): direct H2D, zero scatter.
        if (!ls.full) {
            const auto& t = tensors_[ls.slots[0]];
            for (int b = 0; b < blocks_; ++b) {
                aclrtStream stream = streams_[b % lanes_];
                ACL_CHECK(aclrtMemcpyAsync(DisjointOutput(t, dstId_[b]), t.bytes,
                                           Input(b) + t.layered, t.bytes,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.h2dCalls;
                ++s.ios;
                s.bytes += t.bytes;
            }
            return;
        }

        // - 21 full layers: build & upload dynamic dst_table for this layer,
        //   then H2D contiguous 100,864 B blocks into per-lane staging and launch Triton
        //   every chunkBlocks_ blocks per lane.
        const int perLane = blocks_ / lanes_;
        const int numChunks = perLane / chunkBlocks_;
        const size_t fullBaseEntries = static_cast<size_t>(ls.fullIdx) * blocks_ * 3;
        const size_t laneEntries = static_cast<size_t>(perLane) * 3;
        const size_t laneBytes = laneEntries * sizeof(uint64_t);

        const auto& t0 = tensors_[ls.slots[0]];
        const auto& t1 = tensors_[ls.slots[1]];
        const auto& t2 = tensors_[ls.slots[2]];

        for (int b = 0; b < blocks_; ++b) {
            const int lane = b % lanes_;
            const int local = b / lanes_;
            uint64_t* row =
                hostTable_ + fullBaseEntries + static_cast<size_t>(lane) * laneEntries +
                static_cast<size_t>(local) * 3;
            row[0] = reinterpret_cast<uint64_t>(DisjointOutput(t0, dstId_[b]));
            row[1] = reinterpret_cast<uint64_t>(DisjointOutput(t1, dstId_[b]));
            row[2] = reinterpret_cast<uint64_t>(DisjointOutput(t2, dstId_[b]));
        }

        for (int j = 0; j < lanes_; ++j) {
            const size_t entryOff = fullBaseEntries + static_cast<size_t>(j) * laneEntries;
            ACL_CHECK(aclrtMemcpyAsync(
                reinterpret_cast<void*>(deviceTable_ + entryOff * sizeof(uint64_t)), laneBytes,
                hostTable_ + entryOff, laneBytes, ACL_MEMCPY_HOST_TO_DEVICE, streams_[j]));
            ++s.dstUploadCalls;
        }

        const int fullLaunchBase = ls.fullIdx * lanes_ * numChunks;
        for (int c = 0; c < numChunks; ++c) {
            for (int slot = 0; slot < chunkBlocks_; ++slot) {
                const int local = c * chunkBlocks_ + slot;
                for (int j = 0; j < lanes_; ++j) {
                    const int b = local * lanes_ + j;
                    auto* dstStage = static_cast<Byte*>(stage_[j]) +
                                     static_cast<size_t>(slot) * kFullLayerBytes;
                    ACL_CHECK(aclrtMemcpyAsync(dstStage, kFullLayerBytes, Input(b) + layerBase,
                                               kFullLayerBytes, ACL_MEMCPY_HOST_TO_DEVICE,
                                               streams_[j]));
                    ++s.h2dCalls;
                    s.bytes += kFullLayerBytes;
                    s.ios += 3;
                }
            }
            for (int j = 0; j < lanes_; ++j) {
                if (launch_(fullLaunchBase + j * numChunks + c)) {
                    throw std::runtime_error("Layerwise Triton scatter launch failed");
                }
                ++s.kernelCalls;
            }
        }
    }

    void DrainStreams(Sample& s)
    {
        for (int j = 0; j < lanes_; ++j) {
            ACL_CHECK(aclrtSynchronizeStream(streams_[j]));
            ++s.streamSyncCalls;
        }
    }

public:
    LayerTritonBench(Scheme scheme, HostMemMode memMode, int blocks, int chunkBlocks,
                     aclrtStream* external, Prepare prepare, Launch launch)
        : scheme_(scheme),
          memMode_(memMode),
          blocks_(blocks),
          lanes_(LanesForScheme(scheme)),
          chunkBlocks_(scheme >= LayerTriton1Blk4s ? chunkBlocks : 1),
          isPacked_(scheme == LayerPacked4s),
          isTriton_(scheme >= LayerTriton1Blk4s),
          launch_(launch),
          ownsStreams_(external == nullptr),
          hostId_(blocks),
          dstId_(blocks)
    {
        BuildLayout();
        std::iota(hostId_.begin(), hostId_.end(), 0);
        std::shuffle(hostId_.begin(), hostId_.end(), std::mt19937(53));

        const size_t dataBytes = static_cast<size_t>(blocks_) * kLayerStride;
        const size_t tableBytes =
            isTriton_ ? static_cast<size_t>(kFullLayers) * blocks_ * 3 * sizeof(uint64_t) : 0;
        const size_t totalHost = (dataBytes + tableBytes + 4095) & ~size_t(4095);
        AllocateHost(totalHost);
        ReportHostNumaMaps(host_, hostBytes_, memMode_);

        ACL_CHECK(aclrtMalloc(&output_, static_cast<size_t>(blocks_) * kPayload,
                              ACL_MEM_MALLOC_HUGE_FIRST));

        for (int j = 0; j < lanes_; ++j) {
            if (external) {
                streams_[j] = external[j];
            } else {
                ACL_CHECK(aclrtCreateStream(&streams_[j]));
            }
            if (isTriton_) {
                const size_t stageBytes = static_cast<size_t>(chunkBlocks_) * kFullLayerBytes;
                ACL_CHECK(aclrtMalloc(&stage_[j], stageBytes, ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }

        if (isTriton_) {
            hostTable_ = reinterpret_cast<uint64_t*>(host_ + dataBytes);
            // Fixed source addresses per lane: [lane][slot][3] -> Attn (+0), Index (+83968), Scale (+100352)
            std::vector<uint64_t> sources(static_cast<size_t>(lanes_) * chunkBlocks_ * 3, 0);
            for (int j = 0; j < lanes_; ++j) {
                for (int slot = 0; slot < chunkBlocks_; ++slot) {
                    const uint64_t slotBase = reinterpret_cast<uint64_t>(stage_[j]) +
                                              static_cast<uint64_t>(slot) * kFullLayerBytes;
                    const size_t off = (static_cast<size_t>(j) * chunkBlocks_ + slot) * 3;
                    sources[off + 0] = slotBase;
                    sources[off + 1] = slotBase + kAttention;
                    sources[off + 2] = slotBase + kAttention + kIndex;
                }
            }
            if (prepare(sources.data(), &deviceTable_) || !deviceTable_) {
                throw std::runtime_error("Layerwise Triton preparation failed");
            }
        }
    }

    ~LayerTritonBench()
    {
        for (int j = 0; j < lanes_; ++j) {
            if (stage_[j]) { (void)aclrtFree(stage_[j]); }
            if (ownsStreams_ && streams_[j]) { (void)aclrtDestroyStream(streams_[j]); }
        }
        if (output_) { (void)aclrtFree(output_); }
        ReleaseHost();
    }

    LayerTritonBench(const LayerTritonBench&) = delete;
    LayerTritonBench& operator=(const LayerTritonBench&) = delete;

    void Seed(uint32_t key)
    {
        for (int b = 0; b < blocks_; ++b) {
            Byte* blockBase = Input(b);
            for (const auto& t : tensors_) {
                auto* p = reinterpret_cast<uint64_t*>(blockBase + t.layered);
                const uint64_t baseVal =
                    (uint64_t(key) << 48) + static_cast<uint64_t>(b) * kLayerStride + t.layered;
                for (size_t i = 0; i < t.bytes / sizeof(uint64_t); ++i) {
                    p[i] = (baseVal + i) * 0x9e3779b97f4a7c15ULL;
                }
            }
        }
        ACL_CHECK(aclrtMemset(output_, static_cast<size_t>(blocks_) * kPayload, 0xa5,
                              static_cast<size_t>(blocks_) * kPayload));
    }

    void Verify()
    {
        std::vector<int> inverse(blocks_);
        for (int b = 0; b < blocks_; ++b) { inverse[dstId_[b]] = b; }

        if (isPacked_) {
            std::vector<Byte> scratch(static_cast<size_t>(blocks_) * kFullLayerBytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ls = layers_[l];
                const size_t bytes = static_cast<size_t>(blocks_) * ls.layerBytes;
                ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), LayerPackedOutput(ls, 0),
                                      bytes, ACL_MEMCPY_DEVICE_TO_HOST));
                const size_t layerBase = static_cast<size_t>(l) * kShard;
                for (int id = 0; id < blocks_; ++id) {
                    const Byte* expected = Input(inverse[id]) + layerBase;
                    if (std::memcmp(expected,
                                    scratch.data() + static_cast<size_t>(id) * ls.layerBytes,
                                    ls.layerBytes) != 0) {
                        throw std::runtime_error("layer-packed verification failed at layer " +
                                                 std::to_string(l) + " dst block " +
                                                 std::to_string(id));
                    }
                }
            }
            return;
        }

        std::vector<Byte> scratch(kAttention * static_cast<size_t>(blocks_));
        for (const auto& t : tensors_) {
            ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), DisjointOutput(t, 0),
                                  static_cast<size_t>(blocks_) * t.bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            for (int id = 0; id < blocks_; ++id) {
                const Byte* expected = Input(inverse[id]) + t.layered;
                if (std::memcmp(expected, scratch.data() + static_cast<size_t>(id) * t.bytes,
                                t.bytes) != 0) {
                    throw std::runtime_error("layerwise verification failed at dst block " +
                                             std::to_string(id) + " layered offset " +
                                             std::to_string(t.layered));
                }
            }
        }
    }

    Sample Round(unsigned seed)
    {
        std::iota(dstId_.begin(), dstId_.end(), 0);
        std::shuffle(dstId_.begin(), dstId_.end(), std::mt19937(seed));

        Sample s{};
        s.submitCpu = sched_getcpu();
        const double cpuStart = CpuMs();
        const auto tBegin = Clock::now();
        auto tPhaseStart = tBegin;
        for (int l = 0; l < kLayers; ++l) {
            SubmitLayer(l, s);
            const auto tSub = Clock::now();
            DrainStreams(s);
            const auto tDone = Clock::now();
            s.submitMs += DiffMs(tPhaseStart, tSub);
            s.waitMs += DiffMs(tSub, tDone);
            tPhaseStart = tDone;
        }
        s.wallMs = DiffMs(tBegin, tPhaseStart);
        s.cpuMs = CpuMs() - cpuStart;
        return s;
    }
};

}  // namespace

extern "C" int RunLayerTriton(int device, int schemeId, int memModeId, int blocks, int chunkBlocks,
                              int warmup, int rounds, int repeat, aclrtStream* external,
                              Prepare prepare, Launch launch, Sample* samples)
{
    try {
        const auto scheme = static_cast<Scheme>(schemeId);
        const bool isTriton = (schemeId >= LayerTriton1Blk4s && schemeId <= LayerTriton512Blk1s);
        const int lanes = LanesForScheme(scheme);
        const int effChunk = isTriton ? chunkBlocks : 1;
        if (schemeId < LayerNative4s || schemeId > LayerTriton512Blk1s || memModeId < MallocHost ||
            memModeId > MmapRegisterPinnedMapped || blocks < 4 || blocks > 512 ||
            blocks % lanes != 0 || effChunk < 1 || (blocks / lanes) % effChunk != 0 || rounds < 1 ||
            warmup < 0 || !samples ||
            (isTriton ? (!external || !prepare || !launch) : (external || prepare || launch))) {
            throw std::invalid_argument("invalid RunLayerTriton arguments");
        }
        if (!external) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            LayerTritonBench bench(scheme, static_cast<HostMemMode>(memModeId), blocks, effChunk,
                                   external, prepare, launch);
            const uint32_t seedBase = static_cast<uint32_t>(repeat) * 1000003u;
            bench.Seed(static_cast<uint32_t>(repeat * 17 + schemeId));
            (void)bench.Round(seedBase + 1u);
            bench.Verify();

            for (int w = 0; w < warmup; ++w) {
                (void)bench.Round(seedBase + 100u + static_cast<unsigned>(w));
            }

            bench.Seed(static_cast<uint32_t>(repeat * 31 + schemeId + 99));
            for (int r = 0; r < rounds; ++r) {
                samples[r] = bench.Round(seedBase + 1000u + static_cast<unsigned>(r));
            }
            bench.Verify();
        }
        if (!external) {
            ACL_CHECK(aclrtResetDevice(device));
            ACL_CHECK(aclFinalize());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "layerwise triton benchmark scheme=%d mem=%d failed: %s\n", schemeId,
                     memModeId, e.what());
        std::fflush(stderr);
        return 1;
    }
}
