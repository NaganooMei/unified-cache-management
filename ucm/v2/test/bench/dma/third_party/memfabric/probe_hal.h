/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/

// Standalone loader. Resolve only the symbols needed for each probe.
#pragma once
#include <cstddef>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include "dl_hal_api_def.h"

namespace ock::mf {
class DlHalApi {
    template <class F>
    static void Resolve(F& fn, const char* name)
    {
        static void* handle = Library();
        if (!handle) { throw std::runtime_error("dlopen libascend_hal.so failed"); }
        fn = reinterpret_cast<F>(dlsym(handle, name));
        if (!fn) { throw std::runtime_error(std::string("missing ") + name); }
    }
    static void* Library()
    {
        static void* lib = dlopen("libascend_hal.so", RTLD_NOW | RTLD_LOCAL);
        return lib;
    }
    static void* RuntimeLibrary()
    {
        static void* lib = []() -> void* {
            void* h = dlopen("libruntime.so", RTLD_LAZY | RTLD_NOLOAD);
            if (!h) { h = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL); }
            return h;
        }();
        return lib;
    }
    template <class F>
    static void ResolveRuntime(F& fn, const char* name)
    {
        void* sym = dlsym(RTLD_DEFAULT, name);
        if (!sym) {
            void* handle = RuntimeLibrary();
            if (!handle) { throw std::runtime_error("dlopen libruntime.so failed"); }
            sym = dlsym(handle, name);
        }
        if (!sym) { throw std::runtime_error(std::string("missing ") + name); }
        fn = reinterpret_cast<F>(sym);
    }
public:
    inline static int (*RtStreamGetSqid)(void*, uint32_t*) = nullptr;
    inline static int (*RtStreamGetCqid)(void*, uint32_t*, uint32_t*) = nullptr;

    static void LoadRuntimeStream()
    {
        ResolveRuntime(RtStreamGetSqid, "rtStreamGetSqid");
        ResolveRuntime(RtStreamGetCqid, "rtStreamGetCqid");
    }
    inline static int (*HalResourceIdAlloc)(uint32_t, struct halResourceIdInputInfo *, struct halResourceIdOutputInfo *) = nullptr;
    inline static int (*HalResourceIdFree)(uint32_t, struct halResourceIdInputInfo *) = nullptr;
    inline static int (*HalResourceConfig)(uint32_t, struct halResourceIdInputInfo *, struct halResourceConfigInfo *) = nullptr;
    inline static int (*HalMemAlloc)(void **, uint64_t, uint64_t) = nullptr;
    inline static int (*HalMemFree)(void *) = nullptr;
    inline static int (*HalSqCqAllocate)(uint32_t, halSqCqInputInfo *, halSqCqOutputInfo *) = nullptr;
    inline static int (*HalSqCqFree)(uint32_t, halSqCqFreeInfo *) = nullptr;
    inline static int (*HalSqCqQuery)(uint32_t devId, struct halSqCqQueryInfo *info) = nullptr;
    inline static int (*HalSqTaskSend)(uint32_t, halTaskSendInfo *) = nullptr;
    inline static int (*HalCqReportRecv)(uint32_t, halReportRecvInfo *) = nullptr;

    static void LoadStream()
    {
        Resolve(HalResourceIdAlloc, "halResourceIdAlloc");
        Resolve(HalResourceIdFree, "halResourceIdFree");
        Resolve(HalResourceConfig, "halResourceConfig");
        Resolve(HalMemAlloc, "halMemAlloc");
        Resolve(HalMemFree, "halMemFree");
        Resolve(HalSqCqAllocate, "halSqCqAllocate");
        Resolve(HalSqCqFree, "halSqCqFree");
        Resolve(HalSqCqQuery, "halSqCqQuery");
        Resolve(HalSqTaskSend, "halSqTaskSend");
        Resolve(HalCqReportRecv, "halCqReportRecv");
    }

    inline static int (*HalMemAddressReserve)(void **, size_t, size_t, void *, uint64_t) = nullptr;
    inline static int (*HalMemAddressFree)(void *) = nullptr;
    inline static int (*HalMemCreate)(drv_mem_handle_t **, size_t, const struct drv_mem_prop *, uint64_t) = nullptr;
    inline static int (*HalMemMap)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t) = nullptr;
    inline static int (*HalMemSetAccess)(void *, size_t, struct drv_mem_access_desc *, size_t) = nullptr;
    inline static int (*HalMemUnmap)(void *) = nullptr;
    inline static int (*HalMemRelease)(drv_mem_handle_t *) = nullptr;

    static void LoadMemory()
    {
        Resolve(HalMemAddressReserve, "halMemAddressReserve");
        Resolve(HalMemAddressFree, "halMemAddressFree");
        Resolve(HalMemCreate, "halMemCreate");
        Resolve(HalMemMap, "halMemMap");
        Resolve(HalMemSetAccess, "halMemSetAccess");
        Resolve(HalMemUnmap, "halMemUnmap");
        Resolve(HalMemRelease, "halMemRelease");
    }

    inline static int (*HalMemExport)(drv_mem_handle_t *, drv_mem_handle_type, uint64_t, struct MemShareHandle *) = nullptr;
    inline static int (*HalMemImport)(drv_mem_handle_type, struct MemShareHandle *, uint32_t, drv_mem_handle_t **) = nullptr;
    inline static int (*HalMemTransShareableHandle)(drv_mem_handle_type, struct MemShareHandle *, uint32_t *, uint64_t *) = nullptr;
    inline static int (*HalMemSetPidToShareableHandle)(uint64_t, int*, uint32_t) = nullptr;

    inline static int (*ExportLocal)(drv_mem_handle_t *, drv_mem_handle_type, uint64_t, uint64_t *) = nullptr;
    inline static int (*ImportLocal)(uint64_t, uint32_t, drv_mem_handle_t **) = nullptr;

    static void LoadLocal()
    {
        Resolve(ExportLocal, "halMemExportToShareableHandle");
        Resolve(ImportLocal, "halMemImportFromShareableHandle");
        Resolve(HalMemSetPidToShareableHandle, "halMemSetPidToShareableHandle");
    }

    static void LoadShare()
    {
        Resolve(HalMemExport, "halMemExportToShareableHandleV2");
        Resolve(HalMemImport, "halMemImportFromShareableHandleV2");
        Resolve(HalMemTransShareableHandle, "halMemTransShareableHandle");
        Resolve(HalMemSetPidToShareableHandle, "halMemSetPidToShareableHandle");
    }
};
}  // namespace ock::mf
