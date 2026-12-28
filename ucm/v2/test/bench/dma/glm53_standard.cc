// SPDX-License-Identifier: Apache-2.0
// Single-submitter GLM-5.3 H2D benchmark. See GLM53_STANDARD.md.
#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Byte = unsigned char;
using Prepare = int (*)(const uint64_t*, uint64_t*);
using Launch = int (*)(int);
constexpr int kLayers = 78, kIO = 120, kLanes = 4;
constexpr size_t kPayload = 6904320, kStride = 6905856, kShard = 102400;
constexpr size_t kAttention = 83968, kIndex = 16384, kScale = 512;
static_assert(sizeof(void*) == 8);
static_assert(78 * kAttention + 21 * (kIndex + kScale) == kPayload);

enum Case {
    Whole = 1,
    WholeBatch1,
    WholeBatch4,
    Bounce,
    Triton,
    Layer,
    LayerBatch1,
    LayerBatch4,
    WholeEvent,
    LayerEvent
};

void Check(aclError rc, const char* op)
{
    if (rc != ACL_SUCCESS) {
        throw std::runtime_error(std::string(op) + " rc=" + std::to_string(rc));
    }
}
#define ACL_CHECK(op) Check((op), #op)

double Cpu()
{
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) { throw std::runtime_error("thread clock"); }
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

double Since(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Flat C ABI shared with run_glm53_standard.py.
struct Sample {
    double wall, submit, wait, cpu, build, h2d, d2d, kernel, tableBuild, tableUpload,
        tableUploadWall, record, query, eventSync, streamSync, fullSubmit, sharedSubmit;
    uint64_t bytes, ios, copies, scatters, launches, uploads, records, queries, pending, eventSyncs,
        streamSyncs, ghosts;
};

// One entry per real tensor. A layer has three logical slots, but either one
// or three destinations. Device offsets index independent [tensor][block] planes.
struct Tensor {
    size_t bytes, packed, layered, plane;
};
struct Row {
    bool full;
    std::array<int, 3> slots;
};
struct Batch {
    std::vector<void*> src, dst;
    std::vector<size_t> sizes, limits;
    aclrtMemcpyBatchAttr attr{};
    size_t first = 0;
    void Init(int device, size_t capacity)
    {
        src.reserve(capacity);
        dst.reserve(capacity);
        sizes.reserve(capacity);
        limits.reserve(capacity);
        attr.srcLoc = aclrtMemLocation{0, ACL_MEM_LOCATION_TYPE_HOST};
        attr.dstLoc = aclrtMemLocation{static_cast<uint32_t>(device), ACL_MEM_LOCATION_TYPE_DEVICE};
    }
    void Clear()
    {
        src.clear();
        dst.clear();
        sizes.clear();
        limits.clear();
    }
    void Add(void* from, void* to, size_t n)
    {
        src.push_back(from);
        dst.push_back(to);
        sizes.push_back(n);
        limits.push_back(n);
    }
    void Submit(aclrtStream stream)
    {
        ACL_CHECK(aclrtMemcpyBatchAsyncV2(dst.data(), limits.data(), src.data(), sizes.data(),
                                          sizes.size(), &attr, &first, 1, stream));
    }
};

class Bench {
    const Case mode;
    const int blocks;
    const bool layer, batch, events, staged;
    const int lanes;
    const size_t stride;
    Launch launch;
    std::array<aclrtStream, kLanes> streams{};
    std::array<void*, kLanes> stage{};
    std::array<Batch, kLanes> lists;
    std::vector<aclrtEvent> pool;
    std::vector<Row> layers;
    std::vector<Tensor> tensors;
    std::vector<int> hostId, dstId;
    std::vector<void*> destinations;
    Byte* host = nullptr;
    size_t mapped = 0;
    bool registered = false;
    void* output = nullptr;
    uint64_t* table = nullptr;
    uint64_t deviceTable = 0;
    Sample s{};
    bool profile = false;

    void Layout()
    {
        size_t offset = 0;
        auto add = [&](size_t n, size_t layered) {
            tensors.push_back({n, offset, layered, offset * blocks});
            offset += n;
            return int(tensors.size()) - 1;
        };
        for (int l = 0; l < kLayers; ++l) {
            // Whole-block order is Indexer/Scale/Attention. Layer order is A/I/S.
            Row row{
                l < 2 || (l - 2) % 4 == 0, {-1, -1, -1}
            };
            const size_t base = l * kShard;
            if (row.full) {
                row.slots[1] = add(kIndex, base + kAttention);
                row.slots[2] = add(kScale, base + kAttention + kIndex);
            }
            row.slots[0] = add(kAttention, base);
            layers.push_back(row);
        }
        if (offset != kPayload || tensors.size() != kIO) { throw std::logic_error("bad layout"); }
    }

    Byte* Input(int b) const { return host + hostId[b] * stride; }
    Byte* Output(const Tensor& t, int id) const
    {
        return static_cast<Byte*>(output) + t.plane + id * t.bytes;
    }

    template <typename F>
    void Measure(double& target, F fn)
    {
        if (!profile) {
            fn();
            return;
        }
        const double start = Cpu();
        fn();
        target += Cpu() - start;
    }

    void Build(int l)
    {
        const int width = layer ? 3 : kIO;
        for (int j = 0; j < lanes; ++j) {
            if (batch) { lists[j].Clear(); }
        }
        for (int b = 0; b < blocks; ++b) {
            for (int i = 0; i < width; ++i) {
                const int idx = layer ? layers[l].slots[i] : i;
                void* dst = idx < 0 ? nullptr : Output(tensors[idx], dstId[b]);
                if (batch) {
                    if (!dst) {
                        ++s.ghosts;
                        continue;
                    }
                    const auto& t = tensors[idx];
                    lists[b % lanes].Add(Input(b) + (layer ? t.layered : t.packed), dst, t.bytes);
                } else if (mode == Triton) {
                    // Each stream receives one contiguous quarter of the table.
                    table[((b % lanes) * (blocks / lanes) + b / lanes) * kIO + i] =
                        reinterpret_cast<uint64_t>(dst);
                } else {
                    destinations[b * width + i] = dst;
                }
            }
        }
    }

    void Upload()
    {
        const size_t perLane = size_t(blocks / lanes) * kIO;
        const auto start = Clock::now();
        Measure(s.tableUpload, [&] {
            for (int j = 0; j < lanes; ++j) {
                const size_t n = perLane * sizeof(uint64_t);
                ACL_CHECK(aclrtMemcpyAsync(reinterpret_cast<void*>(deviceTable + j * n), n,
                                           table + j * perLane, n, ACL_MEMCPY_HOST_TO_DEVICE,
                                           streams[j]));
                ++s.uploads;
            }
        });
        s.tableUploadWall += Since(start);
    }

    void Direct(int b, int l, aclrtStream stream)
    {
        const int width = layer ? 3 : kIO;
        Measure(s.h2d, [&] {
            for (int i = 0; i < width; ++i) {
                auto* dst = destinations[b * width + i];
                if (!dst) {
                    ++s.ghosts;
                    continue;
                }
                const auto& t = tensors[layer ? layers[l].slots[i] : i];
                ACL_CHECK(aclrtMemcpyAsync(dst, t.bytes, Input(b) + (layer ? t.layered : t.packed),
                                           t.bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
                ++s.copies;
                ++s.ios;
                s.bytes += t.bytes;
            }
        });
        if (events) {
            Measure(s.record, [&] { ACL_CHECK(aclrtRecordEvent(pool[b], stream)); });
            ++s.records;
        }
    }

    void Staged(int b, aclrtStream stream)
    {
        auto* buffer = static_cast<Byte*>(stage[b % lanes]);
        Measure(s.h2d, [&] {
            ACL_CHECK(aclrtMemcpyAsync(buffer, kPayload, Input(b), kPayload,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
        });
        ++s.copies;
        s.bytes += kPayload;
        s.ios += kIO;
        if (mode == Triton) {
            Measure(s.kernel, [&] {
                if (launch(b)) { throw std::runtime_error("Triton launch failed"); }
            });
            ++s.launches;
        } else {
            Measure(s.d2d, [&] {
                for (int i = 0; i < kIO; ++i) {
                    const auto& t = tensors[i];
                    ACL_CHECK(aclrtMemcpyAsync(destinations[b * kIO + i], t.bytes,
                                               buffer + t.packed, t.bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
                    ++s.scatters;
                }
            });
        }
    }

    void Submit(int l)
    {
        Measure(mode == Triton ? s.tableBuild : s.build, [&] { Build(l); });
        if (mode == Triton) { Upload(); }
        if (batch) {
            for (int j = 0; j < lanes; ++j) {
                auto& list = lists[j];
                Measure(s.h2d, [&] { list.Submit(streams[j]); });
                ++s.copies;
                s.ios += list.sizes.size();
                s.bytes += std::accumulate(list.sizes.begin(), list.sizes.end(), size_t{0});
            }
            return;
        }
        for (int b = 0; b < blocks; ++b) {
            auto stream = streams[b % lanes];
            if (staged) {
                Staged(b, stream);
            } else {
                Direct(b, l, stream);
            }
        }
    }

    void Drain()
    {
        if (!events) {
            for (int j = 0; j < lanes; ++j) {
                Measure(s.streamSync, [&] { ACL_CHECK(aclrtSynchronizeStream(streams[j])); });
                ++s.streamSyncs;
            }
            return;
        }
        // Mirrors the relay FIFO's completion policy. No overlapping submissions
        // from a reactor or map bookkeeping are included in this ablation.
        for (auto event : pool) {
            aclrtEventRecordedStatus state;
            for (;;) {
                Measure(s.query, [&] { ACL_CHECK(aclrtQueryEventStatus(event, &state)); });
                ++s.queries;
                if (state != ACL_EVENT_RECORDED_STATUS_NOT_READY) { break; }
                ++s.pending;
                std::this_thread::yield();
            }
            Measure(s.eventSync, [&] { ACL_CHECK(aclrtSynchronizeEvent(event)); });
            ++s.eventSyncs;
        }
    }

public:
    Bench(Case id, int n, Launch callback)
        : mode(id),
          blocks(n),
          layer((id >= Layer && id <= LayerBatch4) || id == LayerEvent),
          batch(id == WholeBatch1 || id == WholeBatch4 || id == LayerBatch1 || id == LayerBatch4),
          events(id == WholeEvent || id == LayerEvent),
          staged(id == Bounce || id == Triton),
          lanes(id == WholeBatch1 || id == LayerBatch1 ? 1 : kLanes),
          stride(layer ? kLayers * kShard : kStride),
          launch(callback),
          hostId(n),
          dstId(n),
          destinations(n * kIO)
    {
        Layout();
    }

    ~Bench()
    {
        for (auto stream : streams) {
            if (stream) { aclrtSynchronizeStream(stream); }
        }
        for (auto event : pool) {
            if (event) { aclrtDestroyEvent(event); }
        }
        for (auto buffer : stage) {
            if (buffer) { aclrtFree(buffer); }
        }
        if (output) { aclrtFree(output); }
        if (registered) { aclrtHostUnregister(host); }
        if (host) { munmap(host, mapped); }
        if (mode != Triton) {
            for (auto stream : streams) {
                if (stream) { aclrtDestroyStream(stream); }
            }
        }
    }

    void Setup(int device, aclrtStream* external, Prepare prepare)
    {
        std::iota(hostId.begin(), hostId.end(), 0);
        std::shuffle(hostId.begin(), hostId.end(), std::mt19937(53));
        const size_t dataBytes = stride * blocks;
        const size_t tableBytes = mode == Triton ? sizeof(uint64_t) * kIO * blocks : 0;
        mapped = (dataBytes + tableBytes + 4095) & ~size_t(4095);
        auto* region =
            mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (region == MAP_FAILED) { throw std::runtime_error("mmap failed"); }
        host = static_cast<Byte*>(region);
        std::memset(host, 0, mapped);
        ACL_CHECK(aclrtHostRegisterV2(host, mapped, ACL_HOST_REG_PINNED));
        registered = true;
        std::printf("mmap=%zu registered=PINNED host_stride=%zu table_bytes=%zu lanes=%d\n", mapped,
                    stride, tableBytes, lanes);
        ACL_CHECK(aclrtMalloc(&output, blocks * kPayload, ACL_MEM_MALLOC_HUGE_FIRST));
        for (int j = 0; j < lanes; ++j) {
            if (external) {
                streams[j] = external[j];
            } else {
                ACL_CHECK(aclrtCreateStream(&streams[j]));
            }
            if (staged) { ACL_CHECK(aclrtMalloc(&stage[j], kPayload, ACL_MEM_MALLOC_HUGE_FIRST)); }
            if (batch) { lists[j].Init(device, blocks / lanes * (layer ? 3 : kIO)); }
        }
        if (events) {
            pool.resize(blocks);
            for (auto& event : pool) {
                ACL_CHECK(aclrtCreateEventExWithFlag(&event, ACL_EVENT_CAPTURE_STREAM_PROGRESS));
            }
        }
        if (mode == Triton) {
            table = reinterpret_cast<uint64_t*>(host + dataBytes);
            std::array<uint64_t, kLanes * kIO> sources{};
            for (int j = 0; j < lanes; ++j) {
                for (int i = 0; i < kIO; ++i) {
                    sources[j * kIO + i] = reinterpret_cast<uint64_t>(stage[j]) + tensors[i].packed;
                }
            }
            if (prepare(sources.data(), &deviceTable) || !deviceTable) {
                throw std::runtime_error("Triton preparation failed");
            }
        }
    }

    void Seed(uint32_t key)
    {
        // Identical logical data under different host layouts. A fresh seed and
        // poisoned output distinguish verification from previous warmups.
        for (int b = 0; b < blocks; ++b) {
            for (const auto& t : tensors) {
                auto* p = reinterpret_cast<uint64_t*>(Input(b) + (layer ? t.layered : t.packed));
                uint64_t value = (uint64_t(key) << 48) + b * kPayload + t.packed;
                for (size_t i = 0; i < t.bytes / 8; ++i) {
                    p[i] = (value + i) * 0x9e3779b97f4a7c15ULL;
                }
            }
        }
        ACL_CHECK(aclrtMemset(output, blocks * kPayload, 0xa5, blocks * kPayload));
    }

    void Verify()
    {
        std::vector<int> inverse(blocks);
        for (int b = 0; b < blocks; ++b) { inverse[dstId[b]] = b; }
        std::vector<Byte> scratch(kAttention * blocks);
        for (const auto& t : tensors) {
            ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), Output(t, 0), blocks * t.bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            for (int id = 0; id < blocks; ++id) {
                const auto* expected = Input(inverse[id]) + (layer ? t.layered : t.packed);
                if (std::memcmp(expected, scratch.data() + id * t.bytes, t.bytes)) {
                    throw std::runtime_error("verification failed at destination block " +
                                             std::to_string(id) + " tensor offset " +
                                             std::to_string(t.packed));
                }
            }
        }
    }

    Sample Round(unsigned seed, bool instrument)
    {
        // Request block IDs are inputs. All conversion to pointers is timed.
        std::iota(dstId.begin(), dstId.end(), 0);
        std::shuffle(dstId.begin(), dstId.end(), std::mt19937(seed));
        profile = instrument;
        s = {};
        const double cpuStart = Cpu();
        const auto begin = Clock::now();
        for (int l = 0; l < (layer ? kLayers : 1); ++l) {
            const auto a = Clock::now();
            Submit(l);
            const double submit = Since(a);
            s.submit += submit;
            if (layer) { (layers[l].full ? s.fullSubmit : s.sharedSubmit) += submit; }
            const auto b = Clock::now();
            Drain();
            s.wait += Since(b);
        }
        s.wall = Since(begin);
        s.cpu = Cpu() - cpuStart;
        return s;
    }
};
}  // namespace

extern "C" int RunStandard(int device, int id, int blocks, int warmup, int rounds, int repeat,
                           aclrtStream* external, Prepare prepare, Launch launch, Sample* samples)
{
    try {
        if (id < Whole || id > LayerEvent || blocks < 4 || blocks > 512 || blocks % 4 ||
            rounds < 1 || warmup < 0 || !samples ||
            (id == Triton ? (!external || !prepare || !launch) : (external || prepare || launch))) {
            throw std::invalid_argument("invalid arguments");
        }
        if (!external) {
            ACL_CHECK(aclInit(nullptr));
            ACL_CHECK(aclrtSetDevice(device));
        }
        {
            Bench bench(static_cast<Case>(id), blocks, launch);
            bench.Setup(device, external, prepare);
            for (int profile = 0; profile < 2; ++profile) {
                bench.Seed(1 + profile * 2);
                bench.Round(53, false);  // Includes first compilation.
                bench.Verify();
                for (int i = 0; i < warmup; ++i) { bench.Round(100 + i, false); }
                bench.Seed(2 + profile * 2);
                for (int r = 0; r < rounds; ++r) {
                    samples[profile * rounds + r] = bench.Round(1000003u * repeat + r, profile);
                }
                bench.Verify();
            }
        }
        if (!external) {
            ACL_CHECK(aclrtResetDevice(device));
            ACL_CHECK(aclFinalize());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "standard benchmark case=%d failed: %s\n", id, e.what());
        return 1;
    }
}
