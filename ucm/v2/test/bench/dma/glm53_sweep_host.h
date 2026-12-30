// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <linux/memfd.h>
#include <system_error>
#include <unistd.h>
#include "glm53_layout.h"

namespace {
void ReportPages(Byte* ptr, size_t bytes)
{
    std::ifstream in("/proc/self/smaps");
    std::string line;
    bool active = false;
    auto base = reinterpret_cast<uintptr_t>(ptr);
    while (std::getline(in, line)) {
        unsigned long lo, hi;
        if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2) {
            active = lo < base + bytes && hi > base;
            if (active) { std::printf("vma=%s\n", line.c_str()); }
        } else if (active &&
                   (line.find("PageSize:") != std::string::npos ||
                    line.find("Huge") != std::string::npos ||
                    line.find("PmdMapped:") != std::string::npos || line.find("VmFlags:") == 0)) {
            std::printf("smaps=%s\n", line.c_str());
        }
    }
}

// One allocation per child process. HugeTLB never silently falls back to THP.
class SweepHost {
    int fd_ = -1;
    size_t bytes_ = 0;
    aclrtDrvMemHandle handle_ = nullptr;
    void* va_ = nullptr;
    bool mallocHost_ = false;
    bool registered_ = false;

    void Vmm(int device, int node, bool direct)
    {
        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = ACL_DDR_MEM_HUGE;
        prop.location = {static_cast<uint32_t>(node), ACL_MEM_LOCATION_TYPE_HOST_NUMA};
        size_t gran = 0;
        ACL_CHECK(
            aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &gran));
        if (!gran) { throw std::runtime_error("zero VMM granularity"); }
        bytes_ = ((bytes_ + gran - 1) / gran) * gran;
        std::printf("VMM_granularity=%zu node=%d\n", gran, node);
        ACL_CHECK(aclrtReserveMemAddress(&va_, bytes_, 0, nullptr, 0));
        ACL_CHECK(aclrtMallocPhysical(&handle_, bytes_, &prop, 0));
        ACL_CHECK(aclrtMapMem(va_, bytes_, 0, handle_, 0));
        ptr = static_cast<Byte*>(va_);
        aclrtMemAccessDesc access{};
        access.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
        access.location = {0, ACL_MEM_LOCATION_TYPE_HOST};
        ACL_CHECK(aclrtMemSetAccess(va_, bytes_, &access, 1));
        if (direct) {
            access.location = {static_cast<uint32_t>(device), ACL_MEM_LOCATION_TYPE_DEVICE};
            ACL_CHECK(aclrtMemSetAccess(va_, bytes_, &access, 1));
            alias = va_;
        }
    }

public:
    Byte* ptr = nullptr;
    void* alias = nullptr;

    void Allocate(const std::string& mem, int device, int node, int blocks, bool direct)
    {
        const bool huge = mem == "huge" || mem == "huge-pin";
        const bool pin = mem == "huge-pin" || mem == "memfd-pin";
        if (direct && pin) { throw std::invalid_argument("kernel needs an alias"); }
        const size_t align = huge ? (2u << 20) : static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t requested = size_t(blocks) * kStride;
        bytes_ = (requested + align - 1) / align * align;
        if (mem == "vmm") {
            Vmm(device, node, direct);
        } else if (mem == "malloc") {
            void* p = nullptr;
            ACL_CHECK(aclrtMallocHost(&p, bytes_));
            ptr = static_cast<Byte*>(p);
            mallocHost_ = true;
        } else {
            int flags = MAP_SHARED;
            if (mem == "anon") {
                flags |= MAP_ANONYMOUS;
            } else {
                if (mem != "memfd" && !pin && !huge) { throw std::invalid_argument("mem"); }
                unsigned mode = MFD_CLOEXEC;
                if (huge) { mode |= MFD_HUGETLB | (21U << MFD_HUGE_SHIFT); }
                fd_ = memfd_create("glm53-sweep", mode);
                if (fd_ < 0 || ftruncate(fd_, bytes_)) {
                    throw std::system_error(errno, std::generic_category(), "memfd/ftruncate");
                }
            }
            void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, flags, fd_, 0);
            if (p == MAP_FAILED) {
                throw std::system_error(errno, std::generic_category(), "mmap");
            }
            ptr = static_cast<Byte*>(p);
            if (!huge && fd_ >= 0 && madvise(ptr, bytes_, MADV_HUGEPAGE)) {
                std::printf("madvise_thp_errno=%d\n", errno);
            }
        }
        std::memset(ptr, 0, bytes_);
        if (!va_ && (!mallocHost_ || direct)) {
            const unsigned reg = pin ? ACL_HOST_REG_PINNED : ACL_HOST_REG_MAPPED;
            std::printf("register_flags=%u\n", reg);
            ACL_CHECK(aclrtHostRegisterV2(ptr, bytes_, reg));
            registered_ = true;
            if (direct) { ACL_CHECK(aclrtHostGetDevicePointer(ptr, &alias, 0)); }
        }
        if (direct && !alias) { throw std::runtime_error("null Host alias"); }
        ReportHostNumaMaps(ptr, bytes_, mem.c_str());
        ReportPages(ptr, bytes_);
    }

    ~SweepHost()
    {
        if (registered_) { aclrtHostUnregister(ptr); }
        if (va_) {
            if (ptr) { aclrtUnmapMem(va_); }
            if (handle_) { aclrtFreePhysical(handle_); }
            aclrtReleaseMemAddress(va_);
        } else if (mallocHost_) {
            aclrtFreeHost(ptr);
        } else if (ptr) {
            munmap(ptr, bytes_);
        }
        if (fd_ >= 0) { close(fd_); }
    }
};
}  // namespace
