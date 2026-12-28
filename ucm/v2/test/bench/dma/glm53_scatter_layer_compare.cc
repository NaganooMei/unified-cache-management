// SPDX-License-Identifier: Apache-2.0
// GLM-5.3 Part A (whole-block H2D + Scatter) & Part B (Layerwise H2D) benchmark.
// See GLM53_SCATTER_LAYER_COMPARE.md.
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
#include <sstream>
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
constexpr int kIO = 120;
constexpr int kMaxLanes = 4;
constexpr size_t kPayload = 6904320;
constexpr size_t kWholeStride = 6905856;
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
    // Part A: Whole-block H2D + Scatter
    WholePacked4s = 1,    // 4 streams, 512 x 6.90 MB contiguous H2D (ceiling anchor)
    WholeD2D4s = 2,       // 4 streams, 512 x 6.90 MB H2D + 61,440 aclrtMemcpyAsync D2D
    WholeTriton1Blk = 3,  // 4 streams, 512 x 6.90 MB H2D + 512 Triton Scatter kernels
    WholeTritonChunk = 4, // 4 streams, 512 x 6.90 MB H2D + (512/chunk) Triton Scatter kernels
    // Part B: Layerwise H2D (78 sequential layers, per-layer Stream Sync, no Triton)
    LayerNative4s = 5,      // 4 streams, 61,440 aclrtMemcpyAsync across 78 layers
    LayerPacked4s = 6,      // 4 streams, 39,936 contiguous 82/98.5 KB H2D (ceiling anchor)
    LayerBatch128Blk4s = 7, // 4 streams, 312 BatchV2 calls (128 blk/batch: 128 or 384 IO)
    LayerBatch512Blk1s = 8, // 1 stream, 78 BatchV2 calls (512 blk/batch: 512 or 1536 IO)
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

// Flat C ABI shared with run_glm53_scatter_layer_compare.py.
struct Sample {
    double wallMs;
    double submitMs;
    double waitMs;
    double cpuMs;
    uint64_t bytes;
    uint64_t ios;
    uint64_t h2dCalls;
    uint64_t d2dCalls;
    uint64_t kernelCalls;
    uint64_t dstUploadCalls;
    uint64_t streamSyncCalls;
    int32_t submitCpu;
    int32_t reserved;
};

struct TensorSpec {
    size_t bytes;
    size_t packed;   // offset inside whole-block [0, kPayload)
    size_t layered;  // offset inside layerwise block [0, kLayerStride)
    size_t plane;    // device disjoint plane start
};

struct LayerSpec {
    bool full;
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

class CompareBench {
    const Scheme scheme_;
    const HostMemMode memMode_;
    const int blocks_;
    const int lanes_;
    const int chunkBlocks_;
    const bool isLayer_;
    const bool isPacked_;
    const bool isD2D_;
    const bool isTriton_;
    const bool isBatch_;
    const size_t hostStride_;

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

    uint64_t* hostTable_ = nullptr;
    uint64_t deviceTable_ = 0;

    // Pre-allocated flat arrays to avoid dynamic allocations during timed rounds.
    std::vector<void*> nativeDst_;
    std::vector<void*> batchSrc_;
    std::vector<void*> batchDst_;
    std::vector<size_t> batchSizes_;
    std::vector<size_t> batchLimits_;
    aclrtMemcpyBatchAttr batchAttr_{};
    size_t batchFirst_ = 0;

    void BuildLayout()
    {
        tensors_.clear();
        layers_.clear();
        tensors_.reserve(kIO);
        layers_.reserve(kLayers);

        size_t packedOff = 0;
        size_t layerPackedPlaneOff = 0;
        auto addTensor = [&](size_t bytes, size_t layeredOff) {
            tensors_.push_back({bytes, packedOff, layeredOff, packedOff * static_cast<size_t>(blocks_)});
            packedOff += bytes;
            return static_cast<int>(tensors_.size()) - 1;
        };

        for (int l = 0; l < kLayers; ++l) {
            const bool full = (l < 2) || ((l - 2) % 4 == 0);
            const size_t base = static_cast<size_t>(l) * kShard;
            LayerSpec spec{full, full ? 3 : 1, {-1, -1, -1},
                           full ? kFullLayerBytes : kSharedLayerBytes, layerPackedPlaneOff};
            if (full) {
                // Whole-block order: Indexer, Scale, Attention.
                // Layerwise Host shard order: Attention (+0), Indexer (+83968), Scale (+100352).
                spec.slots[1] = addTensor(kIndex, base + kAttention);
                spec.slots[2] = addTensor(kScale, base + kAttention + kIndex);
            }
            spec.slots[0] = addTensor(kAttention, base);
            layerPackedPlaneOff += spec.layerBytes * static_cast<size_t>(blocks_);
            layers_.push_back(spec);
        }
        if (tensors_.size() != kIO || packedOff != kPayload ||
            layerPackedPlaneOff != kPayload * static_cast<size_t>(blocks_)) {
            throw std::logic_error("GLM-5.3 layout mismatch");
        }
    }

    Byte* Input(int b) const { return host_ + static_cast<size_t>(hostId_[b]) * hostStride_; }

    Byte* DisjointOutput(const TensorSpec& t, int dstBlockId) const
    {
        return static_cast<Byte*>(output_) + t.plane + static_cast<size_t>(dstBlockId) * t.bytes;
    }

    Byte* WholePackedOutput(int dstBlockId) const
    {
        return static_cast<Byte*>(output_) + static_cast<size_t>(dstBlockId) * kPayload;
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
        void* p = mmap(nullptr, hostBytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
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

    void BuildWholeAddresses()
    {
        if (isPacked_) {
            for (int b = 0; b < blocks_; ++b) {
                nativeDst_[b] = WholePackedOutput(dstId_[b]);
            }
            return;
        }
        if (isTriton_) {
            // [lane][localBlock][tensor] contiguous per lane
            const int perLane = blocks_ / lanes_;
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                const int local = b / lanes_;
                uint64_t* row = hostTable_ + (static_cast<size_t>(lane) * perLane + local) * kIO;
                for (int i = 0; i < kIO; ++i) {
                    row[i] = reinterpret_cast<uint64_t>(DisjointOutput(tensors_[i], dstId_[b]));
                }
            }
            return;
        }
        // WholeD2D4s: flat [b][i] destinations
        for (int b = 0; b < blocks_; ++b) {
            for (int i = 0; i < kIO; ++i) {
                nativeDst_[static_cast<size_t>(b) * kIO + i] =
                    DisjointOutput(tensors_[i], dstId_[b]);
            }
        }
    }

    void SubmitWhole(Sample& s)
    {
        BuildWholeAddresses();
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
        if (isD2D_) {
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                aclrtStream stream = streams_[lane];
                ACL_CHECK(aclrtMemcpyAsync(stage_[lane], kPayload, Input(b), kPayload,
                                           ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.h2dCalls;
                s.bytes += kPayload;
                s.ios += kIO;
                auto* stageBase = static_cast<Byte*>(stage_[lane]);
                for (int i = 0; i < kIO; ++i) {
                    const auto& t = tensors_[i];
                    ACL_CHECK(aclrtMemcpyAsync(nativeDst_[static_cast<size_t>(b) * kIO + i],
                                               t.bytes, stageBase + t.packed, t.bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
                    ++s.d2dCalls;
                }
            }
            return;
        }
        // Triton (WholeTriton1Blk or WholeTritonChunk)
        const int perLane = blocks_ / lanes_;
        const size_t perLaneEntries = static_cast<size_t>(perLane) * kIO;
        const size_t perLaneBytes = perLaneEntries * sizeof(uint64_t);
        for (int j = 0; j < lanes_; ++j) {
            ACL_CHECK(aclrtMemcpyAsync(reinterpret_cast<void*>(deviceTable_ + j * perLaneBytes),
                                       perLaneBytes, hostTable_ + j * perLaneEntries, perLaneBytes,
                                       ACL_MEMCPY_HOST_TO_DEVICE, streams_[j]));
            ++s.dstUploadCalls;
        }
        if (scheme_ == WholeTriton1Blk) {
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                ACL_CHECK(aclrtMemcpyAsync(stage_[lane], kPayload, Input(b), kPayload,
                                           ACL_MEMCPY_HOST_TO_DEVICE, streams_[lane]));
                ++s.h2dCalls;
                s.bytes += kPayload;
                s.ios += kIO;
                if (launch_(b)) { throw std::runtime_error("Triton 1-blk scatter launch failed"); }
                ++s.kernelCalls;
            }
            return;
        }
        // WholeTritonChunk: stage chunkBlocks_ blocks per lane, then 1 batched kernel per lane.
        const int numChunks = perLane / chunkBlocks_;
        for (int c = 0; c < numChunks; ++c) {
            for (int slot = 0; slot < chunkBlocks_; ++slot) {
                const int local = c * chunkBlocks_ + slot;
                for (int j = 0; j < lanes_; ++j) {
                    const int b = local * lanes_ + j;
                    auto* dstStage = static_cast<Byte*>(stage_[j]) +
                                     static_cast<size_t>(slot) * kPayload;
                    ACL_CHECK(aclrtMemcpyAsync(dstStage, kPayload, Input(b), kPayload,
                                               ACL_MEMCPY_HOST_TO_DEVICE, streams_[j]));
                    ++s.h2dCalls;
                    s.bytes += kPayload;
                    s.ios += kIO;
                }
            }
            for (int j = 0; j < lanes_; ++j) {
                if (launch_(j * numChunks + c)) {
                    throw std::runtime_error("Triton chunked scatter launch failed");
                }
                ++s.kernelCalls;
            }
        }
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

        if (isBatch_) {
            const int perLane = blocks_ / lanes_;
            const size_t laneCount = static_cast<size_t>(perLane) * static_cast<size_t>(ls.count);
            for (int b = 0; b < blocks_; ++b) {
                const int lane = b % lanes_;
                const int local = b / lanes_;
                const size_t base = static_cast<size_t>(lane) * laneCount +
                                    static_cast<size_t>(local) * static_cast<size_t>(ls.count);
                Byte* srcBlock = Input(b);
                for (int i = 0; i < ls.count; ++i) {
                    const auto& t = tensors_[ls.slots[i]];
                    batchSrc_[base + i] = srcBlock + t.layered;
                    batchDst_[base + i] = DisjointOutput(t, dstId_[b]);
                    batchSizes_[base + i] = t.bytes;
                    batchLimits_[base + i] = t.bytes;
                }
            }
            for (int j = 0; j < lanes_; ++j) {
                const size_t off = static_cast<size_t>(j) * laneCount;
                ACL_CHECK(aclrtMemcpyBatchAsyncV2(
                    batchDst_.data() + off, batchLimits_.data() + off, batchSrc_.data() + off,
                    batchSizes_.data() + off, laneCount, &batchAttr_, &batchFirst_, 1,
                    streams_[j]));
                ++s.h2dCalls;
                s.ios += laneCount;
                s.bytes += static_cast<size_t>(perLane) * ls.layerBytes;
            }
            return;
        }

        // LayerNative4s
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
    }

    void DrainStreams(Sample& s)
    {
        for (int j = 0; j < lanes_; ++j) {
            ACL_CHECK(aclrtSynchronizeStream(streams_[j]));
            ++s.streamSyncCalls;
        }
    }

public:
    CompareBench(Scheme scheme, HostMemMode memMode, int device, int blocks, int chunkBlocks,
                 aclrtStream* external, Prepare prepare, Launch launch)
        : scheme_(scheme),
          memMode_(memMode),
          blocks_(blocks),
          lanes_(scheme == LayerBatch512Blk1s ? 1 : 4),
          chunkBlocks_(scheme == WholeTritonChunk ? chunkBlocks : 1),
          isLayer_(scheme >= LayerNative4s),
          isPacked_(scheme == WholePacked4s || scheme == LayerPacked4s),
          isD2D_(scheme == WholeD2D4s),
          isTriton_(scheme == WholeTriton1Blk || scheme == WholeTritonChunk),
          isBatch_(scheme == LayerBatch128Blk4s || scheme == LayerBatch512Blk1s),
          hostStride_(scheme >= LayerNative4s ? kLayerStride : kWholeStride),
          launch_(launch),
          ownsStreams_(external == nullptr),
          hostId_(blocks),
          dstId_(blocks)
    {
        BuildLayout();
        std::iota(hostId_.begin(), hostId_.end(), 0);
        std::shuffle(hostId_.begin(), hostId_.end(), std::mt19937(53));

        const size_t dataBytes = static_cast<size_t>(blocks_) * hostStride_;
        const size_t tableBytes =
            isTriton_ ? static_cast<size_t>(blocks_) * kIO * sizeof(uint64_t) : 0;
        const size_t totalHost = (dataBytes + tableBytes + 4095) & ~size_t(4095);
        AllocateHost(totalHost);
        ReportHostNumaMaps(host_, hostBytes_, memMode_);

        if (scheme_ == WholePacked4s) {
            nativeDst_.resize(static_cast<size_t>(blocks_));
        } else if (isD2D_) {
            nativeDst_.resize(static_cast<size_t>(blocks_) * kIO);
        } else if (isBatch_) {
            const size_t maxLayerIOs = static_cast<size_t>(blocks_) * 3;
            batchSrc_.resize(maxLayerIOs);
            batchDst_.resize(maxLayerIOs);
            batchSizes_.resize(maxLayerIOs);
            batchLimits_.resize(maxLayerIOs);
            batchAttr_.srcLoc = aclrtMemLocation{0, ACL_MEM_LOCATION_TYPE_HOST};
            batchAttr_.dstLoc =
                aclrtMemLocation{static_cast<uint32_t>(device), ACL_MEM_LOCATION_TYPE_DEVICE};
        }

        ACL_CHECK(aclrtMalloc(&output_, static_cast<size_t>(blocks_) * kPayload,
                              ACL_MEM_MALLOC_HUGE_FIRST));

        for (int j = 0; j < lanes_; ++j) {
            if (external) {
                streams_[j] = external[j];
            } else {
                ACL_CHECK(aclrtCreateStream(&streams_[j]));
            }
            if (isD2D_ || isTriton_) {
                const size_t stageBytes = static_cast<size_t>(chunkBlocks_) * kPayload;
                ACL_CHECK(aclrtMalloc(&stage_[j], stageBytes, ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }

        if (isTriton_) {
            hostTable_ = reinterpret_cast<uint64_t*>(host_ + dataBytes);
            std::vector<uint64_t> sources(static_cast<size_t>(lanes_) * chunkBlocks_ * kIO, 0);
            for (int j = 0; j < lanes_; ++j) {
                for (int slot = 0; slot < chunkBlocks_; ++slot) {
                    const uint64_t slotBase =
                        reinterpret_cast<uint64_t>(stage_[j]) +
                        static_cast<uint64_t>(slot) * kPayload;
                    const size_t off =
                        (static_cast<size_t>(j) * chunkBlocks_ + slot) * kIO;
                    for (int i = 0; i < kIO; ++i) {
                        sources[off + i] = slotBase + tensors_[i].packed;
                    }
                }
            }
            if (prepare(sources.data(), &deviceTable_) || !deviceTable_) {
                throw std::runtime_error("Triton preparation failed");
            }
        }
    }

    ~CompareBench()
    {
        for (int j = 0; j < lanes_; ++j) {
            if (stage_[j]) { (void)aclrtFree(stage_[j]); }
            if (ownsStreams_ && streams_[j]) { (void)aclrtDestroyStream(streams_[j]); }
        }
        if (output_) { (void)aclrtFree(output_); }
        ReleaseHost();
    }

    CompareBench(const CompareBench&) = delete;
    CompareBench& operator=(const CompareBench&) = delete;

    void Seed(uint32_t key)
    {
        for (int b = 0; b < blocks_; ++b) {
            Byte* blockBase = Input(b);
            for (const auto& t : tensors_) {
                const size_t off = isLayer_ ? t.layered : t.packed;
                auto* p = reinterpret_cast<uint64_t*>(blockBase + off);
                const uint64_t baseVal =
                    (uint64_t(key) << 48) + static_cast<uint64_t>(b) * hostStride_ + off;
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

        if (scheme_ == WholePacked4s) {
            std::vector<Byte> scratch(kPayload);
            for (int id = 0; id < blocks_; ++id) {
                ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), WholePackedOutput(id),
                                      kPayload, ACL_MEMCPY_DEVICE_TO_HOST));
                const Byte* expected = Input(inverse[id]);
                if (std::memcmp(expected, scratch.data(), kPayload) != 0) {
                    throw std::runtime_error("whole-packed verification failed at dst block " +
                                             std::to_string(id));
                }
            }
            return;
        }

        if (scheme_ == LayerPacked4s) {
            std::vector<Byte> scratch(static_cast<size_t>(blocks_) * kFullLayerBytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ls = layers_[l];
                const size_t bytes = static_cast<size_t>(blocks_) * ls.layerBytes;
                ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), LayerPackedOutput(ls, 0),
                                      bytes, ACL_MEMCPY_DEVICE_TO_HOST));
                const size_t layerBase = static_cast<size_t>(l) * kShard;
                for (int id = 0; id < blocks_; ++id) {
                    const Byte* expected = Input(inverse[id]) + layerBase;
                    if (std::memcmp(expected, scratch.data() + static_cast<size_t>(id) * ls.layerBytes,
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
            const size_t off = isLayer_ ? t.layered : t.packed;
            for (int id = 0; id < blocks_; ++id) {
                const Byte* expected = Input(inverse[id]) + off;
                if (std::memcmp(expected, scratch.data() + static_cast<size_t>(id) * t.bytes,
                                t.bytes) != 0) {
                    throw std::runtime_error("verification failed at dst block " +
                                             std::to_string(id) + " tensor offset " +
                                             std::to_string(off));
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

        if (!isLayer_) {
            const auto tBegin = Clock::now();
            SubmitWhole(s);
            const auto tSubmitted = Clock::now();
            DrainStreams(s);
            const auto tEnd = Clock::now();
            s.submitMs = DiffMs(tBegin, tSubmitted);
            s.waitMs = DiffMs(tSubmitted, tEnd);
            s.wallMs = DiffMs(tBegin, tEnd);
        } else {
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
        }

        s.cpuMs = CpuMs() - cpuStart;
        return s;
    }
};

}  // namespace

extern "C" int RunScatterLayer(int device, int schemeId, int memModeId, int blocks, int chunkBlocks,
                               int warmup, int rounds, int repeat, aclrtStream* external,
                               Prepare prepare, Launch launch, Sample* samples)
{
    try {
        const bool isTriton = (schemeId == WholeTriton1Blk || schemeId == WholeTritonChunk);
        const int effChunk = (schemeId == WholeTritonChunk) ? chunkBlocks : 1;
        if (schemeId < WholePacked4s || schemeId > LayerBatch512Blk1s || memModeId < MallocHost ||
            memModeId > MmapRegisterPinnedMapped || blocks < 4 || blocks > 512 ||
            blocks % 4 != 0 || effChunk < 1 || (blocks / 4) % effChunk != 0 || rounds < 1 ||
            warmup < 0 || !samples ||
            (isTriton ? (!external || !prepare || !launch) : (external || prepare || launch))) {
            throw std::invalid_argument("invalid RunScatterLayer arguments");
        }
        if (!external) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            CompareBench bench(static_cast<Scheme>(schemeId), static_cast<HostMemMode>(memModeId),
                               device, blocks, effChunk, external, prepare, launch);
            const uint32_t seedBase = static_cast<uint32_t>(repeat) * 1000003u;
            // Pre-verify full correctness on fresh random data before warmup.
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
        std::fprintf(stderr, "scatter/layer benchmark scheme=%d mem=%d failed: %s\n", schemeId,
                     memModeId, e.what());
        std::fflush(stderr);
        return 1;
    }
}
