// SPDX-License-Identifier: Apache-2.0
// Separate entry point compiled with SWEEP_PEER. Reuses the exact Sweep kernel and layout.
#pragma once
#include "glm53_ipc.h"

namespace {
struct SourcePattern : Glm53Layout {
    SourcePattern(int blocks, Byte* data, unsigned key) : Glm53Layout(blocks, false)
    {
        host_ = data;
        Fill(key);
    }
};

// Only the allocating process issues file IO. Check using an independent reference.
void FileRoundTrip(Byte* data, const std::string& dir)
{
    std::vector<Byte> expected(data, data + kStride);
    std::string path = dir + "/.ucm-peer-XXXXXX";
    int fd = mkostemp(path.data(), O_DIRECT | O_CLOEXEC);
    if (fd < 0) { throw std::system_error(errno, std::generic_category(), "DPC open"); }
    IoCheck(unlink(path.c_str()), 0, "DPC unlink");
    int flags = fcntl(fd, F_GETFL);
    Require(flags >= 0 && (flags & O_DIRECT), "missing O_DIRECT");
    IoCheck(pwrite(fd, data, kStride, 0), kStride, "DPC pwrite");
    IoCheck(fdatasync(fd), 0, "DPC fdatasync");
    std::memset(data, 0, kStride);
    IoCheck(pread(fd, data, kStride, 0), kStride, "DPC pread");
    IoCheck(close(fd), 0, "DPC close");
    Require(!std::memcmp(expected.data(), data, kStride), "DPC mismatch");
    std::puts("owner_dpc_verified=1");
}

// Check write access independently of the read engine. No CPU access to the imported VA.
void Dump(Byte* alias, int blocks, unsigned key)
{
    const size_t bytes = size_t(blocks) * kStride;
    std::vector<Byte> pattern(bytes);
    SourcePattern src(blocks, pattern.data(), key);
    void* dev = nullptr;
    ACL_CHECK(aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(dev, bytes, pattern.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    aclrtStream s = nullptr;
    ACL_CHECK(aclrtCreateStream(&s));
    std::puts("peer_dump_start=1");
    for (int i = 0; i < blocks; ++i) {
        const size_t offset = size_t(i) * kStride;
        ACL_CHECK(aclrtMemcpyAsync(alias + offset, kPayload, static_cast<Byte*>(dev) + offset,
                                   kPayload, ACL_MEMCPY_DEVICE_TO_DEVICE, s));
    }
    ACL_CHECK(aclrtSynchronizeStream(s));
    ACL_CHECK(aclrtDestroyStream(s));
    ACL_CHECK(aclrtFree(dev));
    std::puts("peer_dump_complete=1");
}

void Exchange(int sock, bool owner, const Options& o, const std::string& test, const char* dir)
{
    const bool hal = o.mem == "fabric" || o.mem == "local";
    const bool chain = test == "chain";
    const bool write = chain || test == "write";
    const int epochs = chain ? 2 : 1;
    MemShareHandle handle{};
    SweepHost region;
    int fd = -1;
    int32_t pid = 0;
    if (owner) {
        region.Allocate(o.mem, o.device, o.node, o.blocks, false);
        IoCheck(recv(sock, &pid, sizeof(pid), 0), sizeof(pid), "peer PID");
        if (hal) { handle = region.Export(pid); }
        fd = region.File();
        Share(sock, true, fd, handle, hal);
    } else {
        if (hal) { ACL_CHECK(aclrtDeviceGetBareTgid(&pid)); }
        IoCheck(send(sock, &pid, sizeof(pid), MSG_NOSIGNAL), sizeof(pid), "send PID");
        Share(sock, false, fd, handle, hal);
        region.Allocate(o.mem, o.device, o.node, o.blocks, true, fd, hal ? &handle : nullptr);
        std::puts("peer_device_addr_ready=1");
    }
    for (int epoch = 0; epoch < epochs; ++epoch) {
        const unsigned key = 10 + 4 * o.repeat + 2 * epoch;
        int msg = epoch;
        if (owner) {
            SourcePattern src(o.blocks, region.ptr, key);
            if (chain) { FileRoundTrip(region.ptr, dir); }
            IoCheck(send(sock, &msg, sizeof(msg), MSG_NOSIGNAL), sizeof(msg), "send ready");
            IoCheck(recv(sock, &msg, sizeof(msg), 0), sizeof(msg), "receive completion");
            Require(msg == epoch, "wrong completion");
            if (write) {
                std::vector<Byte> ref(size_t(o.blocks) * kStride);
                SourcePattern expected(o.blocks, ref.data(), key + 1);
                Require(!std::memcmp(region.ptr, ref.data(), ref.size()),
                        "dump or padding mismatch");
                if (chain) { FileRoundTrip(region.ptr, dir); }
                std::printf("owner_dump_verified=%d\n", epoch);
            }
        } else {
            IoCheck(recv(sock, &msg, sizeof(msg), 0), sizeof(msg), "receive ready");
            Require(msg == epoch, "wrong epoch");
            auto* alias = static_cast<Byte*>(region.alias);
            if (test != "write") {
                std::printf("peer_read=%s epoch=%d\n", o.engine.c_str(), epoch);
                Sweep(o).Run(alias, key);
            }
            if (write) { Dump(alias, o.blocks, key + 1); }
            IoCheck(send(sock, &msg, sizeof(msg), MSG_NOSIGNAL), sizeof(msg), "send completion");
        }
    }
    if (owner) {
        Byte ack = 0;
        IoCheck(recv(sock, &ack, 1, 0), 1, "peer release");
        Require(ack == 1, "invalid release");
    }
    std::printf("release_begin owner=%d\n", owner);
}

int Process(int sock, bool owner, const Options& o, const std::string& test, const char* dir)
{
    try {
        alarm(230);
        std::printf("owner=%d device=%d mem=%s test=%s blocks=%d\n", owner, o.device, o.mem.c_str(),
                    test.c_str(), o.blocks);
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(o.device));
        Exchange(sock, owner, o, test, dir);
        ACL_CHECK(aclrtResetDevice(o.device));
        ACL_CHECK(aclFinalize());
        std::printf("release_done owner=%d\n", owner);
        if (!owner) {
            const Byte ack = 1;
            IoCheck(send(sock, &ack, 1, MSG_NOSIGNAL), 1, "release");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s failed: %s\n", owner ? "owner" : "peer", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 9) { return 1; }
    const int device = std::stoi(argv[1]), peer = std::stoi(argv[2]), node = std::stoi(argv[3]);
    const std::string mem = argv[4], test = argv[5];
    const int blocks = std::stoi(argv[6]), repeat = std::stoi(argv[7]);
#ifdef SWEEP_KERNEL
    if (test != "direct" && test != "chain") { return 1; }
    const std::string engine = "direct";
#else
    if (test != "d2d" && test != "write") { return 1; }
    const std::string engine = "d2d";
#endif
    if ((blocks != 1 && blocks != 512) || (test == "chain" && blocks != 1) ||
        (mem != "fabric" && mem != "local" && mem != "4k-map" && mem != "2m-map" &&
         mem != "4k-both" && mem != "2m-both")) {
        return 1;
    }
    Options o{device, node, blocks,  blocks == 1 ? 0 : 5, blocks == 1 ? 1 : 20,        repeat,
              engine, mem,  "whole", blocks == 1 ? 1 : 4, engine == "direct" ? 32 : 0, 0};
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv)) { return 1; }
    const auto child = fork();
    if (child < 0) { return 1; }
    if (child == 0) {
        close(sv[0]);
        o.device = peer;
        _exit(Process(sv[1], false, o, test, argv[8]));
    }
    close(sv[1]);
    const int rc = Process(sv[0], true, o, test, argv[8]);
    close(sv[0]);
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) || rc) {
        std::fprintf(stderr, "ipc owner_rc=%d peer_status=%d\n", rc, status);
        return 1;
    }
    std::printf("verified_peer=%s\n", test.c_str());
    return 0;
}
