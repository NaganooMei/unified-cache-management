// Standalone CANN probe. Run each mode in a separate process (a rejected
// D2D operation must not affect the H2D control).
// g++ -std=c++17 -O2 a5_glm53_batch_probe.cc -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lacl_rt -o probe
// ./probe d2d 0
// ./probe layer 0
#include <acl/acl_rt.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
using std::size_t;

static void Check(aclError rc, const char* op)
{
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed rc=%d\n", op, int(rc));
        std::exit(1);
    }
}
#define CHECK(call) Check((call), #call)

struct Copies {
    std::vector<void*> src, dst;
    std::vector<size_t> sizes, limits;
    aclrtMemcpyBatchAttr attr{};
    size_t first = 0;
    void Add(void* from, void* to, size_t n)
    {
        src.push_back(from);
        dst.push_back(to);
        sizes.push_back(n);
        limits.push_back(n);
    }
    aclError Submit(bool batch, bool d2d, aclrtStream stream)
    {
        if (batch) {
            return aclrtMemcpyBatchAsyncV2(dst.data(), limits.data(), src.data(), sizes.data(),
                                           sizes.size(), &attr, &first, 1, stream);
        }
        const auto kind = d2d ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_HOST_TO_DEVICE;
        for (size_t i = 0; i < sizes.size(); ++i) {
            auto rc = aclrtMemcpyAsync(dst[i], limits[i], src[i], sizes[i], kind, stream);
            if (rc != ACL_SUCCESS) { return rc; }
        }
        return ACL_SUCCESS;
    }
};

static double Median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return (v[9] + v[10]) / 2;
}

int main(int argc, char** argv)
{
    if (argc != 3 || (std::strcmp(argv[1], "d2d") && std::strcmp(argv[1], "layer"))) {
        std::fprintf(stderr, "usage: %s d2d|layer DEVICE\n", argv[0]);
        return 1;
    }
    const bool d2d = !std::strcmp(argv[1], "d2d");
    const int device = std::stoi(argv[2]);
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream{};
    CHECK(aclrtCreateStream(&stream));

    constexpr size_t blocks = 512, stride = 102400;
    const size_t payload = d2d ? 6904320 : blocks * 100864;
    const size_t inputBytes = d2d ? payload : blocks * stride;
    // D2D probe uses separated destinations with guard bytes between tensors.
    const size_t outputBytes = d2d ? payload + 120 * 512 : payload;
    void *host{}, *stage{}, *output{};
    CHECK(aclrtMallocHost(&host, inputBytes));
    if (d2d) { CHECK(aclrtMalloc(&stage, payload, ACL_MEM_MALLOC_NORMAL_ONLY)); }
    CHECK(aclrtMalloc(&output, outputBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    auto* input = static_cast<Byte*>(host);
    auto* target = static_cast<Byte*>(output);
    std::vector<Byte> expected(outputBytes, 0xa5), result(outputBytes);
    uint32_t seed = 53;
    for (size_t i = 0; i < inputBytes; ++i) {
        seed = 1664525u * seed + 1013904223u;
        input[i] = Byte(seed >> 24);
    }
    Copies copies;
    const aclrtMemLocation dev{static_cast<uint32_t>(device), ACL_MEM_LOCATION_TYPE_DEVICE};
    copies.attr.srcLoc = d2d ? dev : aclrtMemLocation{0, ACL_MEM_LOCATION_TYPE_HOST};
    copies.attr.dstLoc = dev;
    if (d2d) {
        size_t from = 0, to = 0;
        auto tensor = [&](size_t n) {
            copies.Add(static_cast<Byte*>(stage) + from, target + to, n);
            std::memcpy(expected.data() + to, input + from, n);
            from += n;
            to += n + 512;
        };
        for (int i = 0; i < 21; ++i) {
            tensor(16384);
            tensor(512);
            for (int j = 0; j < (i < 2 ? 1 : 4); ++j) { tensor(83968); }
        }
        if (from != payload || to != outputBytes || copies.sizes.size() != 120) { return 1; }
    } else {
        for (size_t b = 0; b < blocks; ++b) {
            size_t offset = 0;
            for (size_t n : {83968, 16384, 512}) {
                const size_t from = ((b * 197 + 37) % blocks) * stride + offset;
                const size_t to = offset * blocks + b * n;
                copies.Add(input + from, target + to, n);
                std::memcpy(expected.data() + to, input + from, n);
                offset += n;
            }
        }
    }
    int status = 0;
    for (bool batch : {false, true}) {
        const char* api = batch ? "aclrtMemcpyBatchAsyncV2" : "aclrtMemcpyAsync";
        std::printf("%s device=%d stream=1 bytes=%zu segments=%zu api=%s calls=%zu\n",
                    argv[1], device, payload, copies.sizes.size(), api, batch ? 1 : copies.sizes.size());
        CHECK(aclrtMemset(output, outputBytes, 0xa5, outputBytes));
        if (d2d) {
            CHECK(aclrtMemcpyAsync(stage, payload, host, payload, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        }
        std::fflush(stdout);
        auto submit = copies.Submit(batch, d2d, stream);
        auto sync = aclrtSynchronizeStream(stream);
        std::printf("submit_rc=%d sync_rc=%d\n", int(submit), int(sync));
        if (submit != ACL_SUCCESS || sync != ACL_SUCCESS) {
            status = 2;
            break;
        }
        CHECK(aclrtMemcpy(result.data(), outputBytes, output, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        if (result != expected) {
            std::fprintf(stderr, "verification FAILED at byte %zu\n",
                         size_t(std::mismatch(result.begin(), result.end(), expected.begin()).first - result.begin()));
            status = 3;
            break;
        }
        std::puts("verification passed");
        if (d2d) { continue; }  // Capability check only; no single-block throughput claims.
        std::vector<double> enqueue, wall;
        for (int i = -5; i < 20; ++i) {
            const auto start = Clock::now();
            CHECK(copies.Submit(batch, false, stream));
            const auto issued = Clock::now();
            CHECK(aclrtSynchronizeStream(stream));
            const auto done = Clock::now();
            if (i >= 0) {
                enqueue.push_back(std::chrono::duration<double, std::milli>(issued - start).count());
                wall.push_back(std::chrono::duration<double, std::milli>(done - start).count());
            }
        }
        std::printf("submit_wall_p50_ms=%.4f total_p50_ms=%.4f GBps_at_p50=%.3f\n",
                    Median(enqueue), Median(wall), payload / (Median(wall) * 1e6));
    }
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtFree(output));
    if (stage) { CHECK(aclrtFree(stage)); }
    CHECK(aclrtFreeHost(host));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    return status;
}
