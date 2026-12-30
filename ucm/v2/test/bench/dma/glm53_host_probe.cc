// SPDX-License-Identifier: Apache-2.0
// Separate processes so a failed mapping or filesystem test cannot taint a bandwidth run.
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/statfs.h>
#include <sys/wait.h>
#include "glm53_sweep_host.h"

namespace {
constexpr int kBlocks = 1;
static_assert(kStride % 4096 == 0);

void Require(bool cond, const char* msg)
{
    if (!cond) { throw std::runtime_error(msg); }
}

void IoCheck(ssize_t got, ssize_t expected, const char* msg)
{
    if (got < 0) { throw std::system_error(errno, std::generic_category(), msg); }
    if (got != expected) {
        throw std::runtime_error(std::string(msg) + " short IO " + std::to_string(got));
    }
}

void Pattern(Byte* p)
{
    for (size_t i = 0; i < kStride; ++i) {
        p[i] = static_cast<Byte>((i * 17 + i / 4096 + 53) % 251);
    }
}

void VerifyTransfer(Byte* p)
{
    std::vector<Byte> ref(kStride), back(kStride);
    Pattern(ref.data());
    Require(std::memcmp(ref.data(), p, kStride) == 0, "CPU data mismatch");
    void* dev = nullptr;
    ACL_CHECK(aclrtMalloc(&dev, kStride, ACL_MEM_MALLOC_HUGE_FIRST));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    ACL_CHECK(aclrtMemcpyAsync(dev, kStride, p, kStride, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));
    ACL_CHECK(aclrtMemcpy(back.data(), kStride, dev, kStride, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtFree(dev));
    Require(ref == back, "H2D verification failed");
}

void DirectIO(SweepHost& region, const std::string& dir)
{
    std::string name = dir + "/.glm53-XXXXXX";
    int fd = mkostemp(name.data(), O_DIRECT | O_CLOEXEC);
    if (fd < 0) { throw std::system_error(errno, std::generic_category(), "open O_DIRECT"); }
    IoCheck(unlink(name.c_str()), 0, "unlink probe");
    const int flags = fcntl(fd, F_GETFL);
    Require(flags >= 0 && (flags & O_DIRECT), "O_DIRECT flag missing");
    struct statfs fs{};
    IoCheck(fstatfs(fd, &fs), 0, "fstatfs");
    std::printf("direct_dir=%s fs_type=%lx bytes=%zu\n", dir.c_str(),
                static_cast<unsigned long>(fs.f_type), kStride);
    Require(fs.f_type != 0x01021994 && fs.f_type != 0x858458f6, "tmpfs/ramfs is not disk storage");
    Pattern(region.ptr);
    IoCheck(pwrite(fd, region.ptr, kStride, 0), kStride, "O_DIRECT pwrite");
    IoCheck(fdatasync(fd), 0, "fdatasync");
    std::printf("pwrite=ok\n");
    std::memset(region.ptr, 0, kStride);
    IoCheck(pread(fd, region.ptr, kStride, 0), kStride, "O_DIRECT pread");
    IoCheck(close(fd), 0, "close");
    std::printf("pread=ok\n");
    VerifyTransfer(region.ptr);
}

// SCM_RIGHTS passes a real memfd; the Fabric handle stays on the private socket.
void Share(int sock, bool sender, int& fd, MemShareHandle& handle, bool fabric)
{
    iovec data{&handle, sizeof(handle)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov = &data;
    msg.msg_iovlen = 1;
    if (!fabric) {
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
    }
    if (sender) {
        if (!fabric) {
            Require(fd >= 0, "missing shared fd");
            auto* c = CMSG_FIRSTHDR(&msg);
            c->cmsg_level = SOL_SOCKET;
            c->cmsg_type = SCM_RIGHTS;
            c->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));
        }
        IoCheck(sendmsg(sock, &msg, MSG_NOSIGNAL), sizeof(handle), "send mapping");
    } else {
        IoCheck(recvmsg(sock, &msg, MSG_CMSG_CLOEXEC), sizeof(handle), "receive mapping");
        if (!fabric) {
            auto* c = CMSG_FIRSTHDR(&msg);
            Require(!(msg.msg_flags & MSG_CTRUNC) && c && c->cmsg_level == SOL_SOCKET &&
                        c->cmsg_type == SCM_RIGHTS && c->cmsg_len == CMSG_LEN(sizeof(int)),
                    "invalid shared fd");
            std::memcpy(&fd, CMSG_DATA(c), sizeof(fd));
        }
    }
}

void Ipc(SweepHost& region, int sock, bool owner, const std::string& mem, int device, int node)
{
    const bool fabric = mem == "fabric";
    int32_t pid = 0;
    int fd = -1;
    MemShareHandle handle{};
    if (owner) {
        region.Allocate(mem, device, node, kBlocks, false);
        Pattern(region.ptr);
        IoCheck(recv(sock, &pid, sizeof(pid), 0), sizeof(pid), "receive peer");
        if (fabric) { handle = region.Export(pid); }
        fd = region.File();
        Share(sock, true, fd, handle, fabric);
        Byte ack{};
        IoCheck(recv(sock, &ack, 1, 0), 1, "peer verification");
        Require(ack == 1 && region.ptr[0] == 0xbd, "peer write not visible");
    } else {
        if (fabric) { ACL_CHECK(aclrtDeviceGetBareTgid(&pid)); }
        IoCheck(send(sock, &pid, sizeof(pid), MSG_NOSIGNAL), sizeof(pid), "send peer");
        Share(sock, false, fd, handle, fabric);
        region.Allocate(mem, device, node, kBlocks, false, fd, fabric ? &handle : nullptr);
        VerifyTransfer(region.ptr);
        region.ptr[0] = 0xbd;
    }
}

int Run(int device, int node, const std::string& mem, int sock, bool owner, const char* dir)
{
    try {
        alarm(75);
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device));
        {
            SweepHost region;
            if (sock < 0) {
                region.Allocate(mem, device, node, kBlocks, false);
                DirectIO(region, dir);
            } else {
                Ipc(region, sock, owner, mem, device, node);
            }
        }
        ACL_CHECK(aclrtResetDevice(device));
        ACL_CHECK(aclFinalize());
        if (!owner) {
            const Byte ack = 1;
            IoCheck(send(sock, &ack, 1, MSG_NOSIGNAL), 1, "ack");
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
    if (argc != 6) { return 1; }
    const int device = std::stoi(argv[1]), node = std::stoi(argv[2]);
    const std::string kind = argv[4];
    if (kind == "ipc") {
        // Fork before either process initializes CANN or owns allocations.
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv)) { return 1; }
        const auto child = fork();
        if (child < 0) { return 1; }
        if (child == 0) {
            close(sv[0]);
            _exit(Run(device, node, argv[3], sv[1], false, argv[5]));
        }
        close(sv[1]);
        const int rc = Run(device, node, argv[3], sv[0], true, argv[5]);
        close(sv[0]);
        int status = 0;
        if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) ||
            rc) {
            std::fprintf(stderr, "ipc owner_rc=%d peer_status=%d\n", rc, status);
            return 1;
        }
    } else if (kind != "odirect" || Run(device, node, argv[3], -1, true, argv[5])) {
        return 1;
    }
    std::printf("verified=%s\n", argv[4]);
}
