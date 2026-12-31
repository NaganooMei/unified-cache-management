// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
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
#include <unordered_set>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Byte = unsigned char;
constexpr int kLayers = 78;
constexpr int kIO = 120;
constexpr int kMaxLanes = 4;
constexpr size_t kPayload = 6904320;
constexpr size_t kStride = 6905856;
constexpr size_t kAttention = 83968;
constexpr size_t kIndex = 16384;
constexpr size_t kScale = 512;
static_assert(sizeof(void*) == 8);
static_assert(78 * kAttention + 21 * (kIndex + kScale) == kPayload);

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

struct Tensor {
    size_t bytes;
    size_t packed;
    size_t plane;
};

// Locate VMAs overlapping [base, base + size) from /proc/self/maps and emit
// their matching /proc/self/numa_maps lines so host physical page placement
// can be verified for both aclrtMallocHost and mmap allocations.
void ReportHostNumaMaps(const void* base, size_t size, const char* tag)
{
    const auto begin = reinterpret_cast<uintptr_t>(base);
    const auto end = begin + size;
    std::printf("host_mem=%s host_base=0x%llx host_bytes=%zu submit_cpu=%d\n", tag,
                static_cast<unsigned long long>(begin), size, sched_getcpu());

    std::unordered_set<uintptr_t> vmaStarts;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        const auto dash = line.find('-');
        const auto space = line.find(' ');
        if (dash == std::string::npos || space == std::string::npos || dash > space) { continue; }
        try {
            const uintptr_t s = std::stoull(line.substr(0, dash), nullptr, 16);
            const uintptr_t e = std::stoull(line.substr(dash + 1, space - dash - 1), nullptr, 16);
            if (e > begin && s < end) { vmaStarts.insert(s); }
        } catch (...) {
            continue;
        }
    }

    std::ifstream numa("/proc/self/numa_maps");
    int matched = 0;
    while (std::getline(numa, line)) {
        const auto space = line.find(' ');
        if (space == std::string::npos) { continue; }
        try {
            const uintptr_t s = std::stoull(line.substr(0, space), nullptr, 16);
            if (vmaStarts.count(s)) {
                std::printf("numa_maps=%s\n", line.c_str());
                ++matched;
            }
        } catch (...) {
            continue;
        }
    }
    if (matched == 0) { std::printf("numa_maps=UNAVAILABLE(vmas=%zu)\n", vmaStarts.size()); }
    std::fflush(stdout);
}

// All probes use the same payload, Host permutation, HBM layout and full readback.
class Glm53Layout {
protected:
    const int blocks_;
    const bool isPacked_;
    std::vector<Tensor> tensors_;
    std::vector<int> hostId_;
    std::vector<int> dstId_;
    Byte* host_{nullptr};
    void* output_{nullptr};

    Glm53Layout(int blocks, bool packed)
        : blocks_(blocks), isPacked_(packed), hostId_(blocks), dstId_(blocks)
    {
        InitLayout();
        std::iota(hostId_.begin(), hostId_.end(), 0);
        std::shuffle(hostId_.begin(), hostId_.end(), std::mt19937(53));
    }

    void InitLayout()
    {
        size_t offset = 0;
        auto add = [&](size_t n) {
            tensors_.push_back({n, offset, offset * static_cast<size_t>(blocks_)});
            offset += n;
        };
        // Exact GLM-5.3 whole-block order:
        // [16384, 512, 83968] * 2 + [16384, 512, 83968, 83968, 83968, 83968] * 19
        for (int l = 0; l < kLayers; ++l) {
            const bool full = l < 2 || (l - 2) % 4 == 0;
            if (full) {
                add(kIndex);
                add(kScale);
            }
            add(kAttention);
        }
        if (offset != kPayload || tensors_.size() != kIO) {
            throw std::logic_error("unexpected GLM-5.3 whole-block layout");
        }
    }

    Byte* Input(int b) const { return host_ + static_cast<size_t>(hostId_[b]) * kStride; }

    Byte* DisjointOutput(const Tensor& t, int id) const
    {
        return static_cast<Byte*>(output_) + t.plane + static_cast<size_t>(id) * t.bytes;
    }

    Byte* PackedOutput(int id) const
    {
        return static_cast<Byte*>(output_) + static_cast<size_t>(id) * kPayload;
    }

    void Fill(uint32_t key)
    {
        for (int b = 0; b < blocks_; ++b) {
            Byte* blockBase = Input(b);
            for (const auto& t : tensors_) {
                auto* p = reinterpret_cast<uint64_t*>(blockBase + t.packed);
                const uint64_t baseVal =
                    (uint64_t(key) << 48) + static_cast<uint64_t>(b) * kPayload + t.packed;
                for (size_t i = 0; i < t.bytes / sizeof(uint64_t); ++i) {
                    p[i] = (baseVal + i) * 0x9e3779b97f4a7c15ULL;
                }
            }
        }
    }

    void Seed(uint32_t key)
    {
        Fill(key);
        ACL_CHECK(aclrtMemset(output_, static_cast<size_t>(blocks_) * kPayload, 0xa5,
                              static_cast<size_t>(blocks_) * kPayload));
    }

    void Verify(size_t prefix = SIZE_MAX)
    {
        std::vector<int> inverse(blocks_);
        for (int b = 0; b < blocks_; ++b) { inverse[dstId_[b]] = b; }

        if (isPacked_) {
            std::vector<Byte> scratch(kPayload);
            for (int id = 0; id < blocks_; ++id) {
                ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), PackedOutput(id), kPayload,
                                      ACL_MEMCPY_DEVICE_TO_HOST));
                const Byte* expected = Input(inverse[id]);
                if (std::memcmp(expected, scratch.data(), kPayload) != 0) {
                    throw std::runtime_error("packed H2D verification failed at dst block " +
                                             std::to_string(id));
                }
            }
            return;
        }

        std::vector<Byte> untouched;
        if (prefix != SIZE_MAX) { untouched.assign(kAttention, 0xa5); }
        std::vector<Byte> scratch(kAttention * static_cast<size_t>(blocks_));
        for (const auto& t : tensors_) {
            ACL_CHECK(aclrtMemcpy(scratch.data(), scratch.size(), DisjointOutput(t, 0),
                                  static_cast<size_t>(blocks_) * t.bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            for (int id = 0; id < blocks_; ++id) {
                const size_t op = size_t(inverse[id]) * kIO + (&t - tensors_.data());
                const Byte* expected = op < prefix ? Input(inverse[id]) + t.packed : untouched.data();
                if (std::memcmp(expected, scratch.data() + static_cast<size_t>(id) * t.bytes,
                                t.bytes) != 0) {
                    const auto* actual = scratch.data() + static_cast<size_t>(id) * t.bytes;
                    size_t off = 0;
                    while (off < t.bytes && expected[off] == actual[off]) { ++off; }
                    if (off == t.bytes) { throw std::runtime_error("unstable readback"); }
                    const size_t ti = &t - tensors_.data();
                    const int slot = hostId_[inverse[id]];
                    std::fprintf(stderr, "first_mismatch logical=%d host_slot=%d dst=%d tensor=%zu "
                                 "logical_op=%zu global_host_op=%zu byte=%zu expected=%u actual=%u\n",
                                 inverse[id], slot, id, ti, op, size_t(slot) * kIO + ti, off,
                                 unsigned(expected[off]), unsigned(actual[off]));
                    throw std::runtime_error("verification failed at dst block " +
                                             std::to_string(id) + " tensor offset " +
                                             std::to_string(t.packed));
                }
            }
        }
    }
};
}  // namespace
