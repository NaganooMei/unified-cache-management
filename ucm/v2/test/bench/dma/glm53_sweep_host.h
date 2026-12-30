// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <linux/memfd.h>
#include <system_error>
#include <unistd.h>
#include "glm53_layout.h"
#include "third_party/memfabric/probe_hal.h"

namespace {
using MfHal = ock::mf::DlHalApi;

uint32_t LogicDevice(int device)
{
    const auto* soc = aclrtGetSocName();
    if (!soc || !std::strstr(soc, "Ascend950")) { throw std::runtime_error("requires Ascend950"); }
    int32_t id = -1;
    ACL_CHECK(aclrtGetLogicDevIdByUserDevId(device, &id));
    if (id < 0) { throw std::runtime_error("invalid logical device ID"); }
    return static_cast<uint32_t>(id);
}

// Local Host mapping following MemFabric's A5 DRAM_MAP_HOST_VA path.
// This probe does not require a fixed virtual address across processes.
class FabricMemory {
    drv_mem_handle_t* handle_ = nullptr;
    void* va_ = nullptr;
    bool mapped_ = false;
    bool local_ = false;

public:
    Byte* Map(size_t bytes, int device, MemShareHandle* imported, bool local)
    {
        local_ = local;
        MfHal::LoadMemory();
        const auto dev = LogicDevice(device);
        ACL_CHECK(MfHal::HalMemAddressReserve(&va_, bytes, 0, nullptr, 0));
        if (imported && local_) {
            MfHal::LoadLocal();
            uint64_t id{};
            std::memcpy(&id, imported, sizeof(id));
            ACL_CHECK(MfHal::ImportLocal(id, dev, &handle_));
        } else if (imported) {
            MfHal::LoadShare();
            ACL_CHECK(MfHal::HalMemImport(MEM_HANDLE_TYPE_FABRIC, imported, dev, &handle_));
        } else {
            drv_mem_prop prop{MEM_HOST_SIDE, 0, 0, MEM_HUGE_PAGE_TYPE, MEM_DDR_TYPE, 0};
            ACL_CHECK(MfHal::HalMemCreate(&handle_, bytes, &prop, 0));
        }
        ACL_CHECK(MfHal::HalMemMap(va_, bytes, 0, handle_, 0));
        mapped_ = true;
        drv_mem_access_desc access{};
        access.location = {dev, MEM_DEV_SIDE};
        access.type = MEM_ACCESS_TYPE_READWRITE;
        ACL_CHECK(MfHal::HalMemSetAccess(va_, bytes, &access, 1));
        std::printf("fabric_mapped=1 logic_device=%u imported=%d\n", dev, imported != nullptr);
        return static_cast<Byte*>(va_);
    }

    MemShareHandle Export(int peer)
    {
        if (!handle_ || peer <= 0) { throw std::runtime_error("missing peer or allocation"); }
        MemShareHandle share{};
        if (local_) {
            MfHal::LoadLocal();
            uint64_t id{};
            ACL_CHECK(MfHal::ExportLocal(handle_, MEM_HANDLE_TYPE_NONE, 0, &id));
            ACL_CHECK(MfHal::HalMemSetPidToShareableHandle(id, &peer, 1));
            static_assert(sizeof(share) >= sizeof(id));
            std::memcpy(&share, &id, sizeof(id));
            return share;
        }
        MfHal::LoadShare();
        ACL_CHECK(MfHal::HalMemExport(handle_, MEM_HANDLE_TYPE_FABRIC, 0, &share));
        uint32_t server = 0;
        uint64_t local = 0;
        ACL_CHECK(
            MfHal::HalMemTransShareableHandle(MEM_HANDLE_TYPE_FABRIC, &share, &server, &local));
        ACL_CHECK(MfHal::HalMemSetPidToShareableHandle(local, &peer, 1));
        return share;
    }

    ~FabricMemory()
    {
        if (mapped_) { MfHal::HalMemUnmap(va_); }
        if (handle_) { MfHal::HalMemRelease(handle_); }
        if (va_) { MfHal::HalMemAddressFree(va_); }
    }
};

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
    FabricMemory fabric_;
    bool isFabric_ = false;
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

    MemShareHandle Export(int peer) { return fabric_.Export(peer); }
    int File() const { return fd_; }

    void Allocate(const std::string& mem, int device, int node, int blocks, bool direct,
                  int sharedFd = -1, MemShareHandle* imported = nullptr)
    {
        const bool huge = mem == "huge" || mem == "huge-pin" || mem == "2m-map" ||
                          mem == "2m-pin" || mem == "2m-both";
        const bool small = mem == "4k-map" || mem == "4k-pin" || mem == "4k-both";
        const bool both = mem == "4k-both" || mem == "2m-both";
        const bool pin =
            mem == "huge-pin" || mem == "memfd-pin" || mem == "4k-pin" || mem == "2m-pin";
        const bool fabric = mem == "fabric" || mem == "local";
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        if (small && page != 4096) { throw std::runtime_error("4 KiB base pages unavailable"); }
        const size_t align = (huge || fabric) ? (2u << 20) : page;
        const size_t requested = size_t(blocks) * kStride;
        bytes_ = (requested + align - 1) / align * align;
        if (fabric) {
            isFabric_ = true;
            ptr = fabric_.Map(bytes_, device, imported, mem == "local");
            alias = ptr;
        } else if (mem == "vmm") {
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
            } else if (sharedFd >= 0) {
                fd_ = sharedFd;
            } else {
                if (mem != "memfd" && !pin && !huge && !small) {
                    throw std::invalid_argument("mem");
                }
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
            if (small && madvise(ptr, bytes_, MADV_NOHUGEPAGE)) {
                throw std::system_error(errno, std::generic_category(), "MADV_NOHUGEPAGE");
            }
            if (!small && !huge && fd_ >= 0 && madvise(ptr, bytes_, MADV_HUGEPAGE)) {
                std::printf("madvise_thp_errno=%d\n", errno);
            }
        }
        if (sharedFd < 0 && !imported) { std::memset(ptr, 0, bytes_); }
        if (!fabric && !va_ && (!mallocHost_ || direct)) {
            const unsigned reg = both  ? (ACL_HOST_REG_PINNED | ACL_HOST_REG_MAPPED)
                                 : pin ? ACL_HOST_REG_PINNED
                                       : ACL_HOST_REG_MAPPED;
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
        } else if (ptr && !isFabric_) {
            munmap(ptr, bytes_);
        }
        if (fd_ >= 0) { close(fd_); }
    }
};
}  // namespace
