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
// Extracted from HostDataOpSDMA::InitG2GStreamTaskV2 for the standalone probe.
#pragma once
#include "hybm_stream.h"

namespace ock::mf {
extern thread_local size_t davidSends, davidQueries, davidCalls, davidReports, davidRetries;
extern thread_local double davidSendMs;
static_assert(sizeof(RtDavidStarsMemcpySqeT) == 64);
inline int SubmitDavid(HybmStream* hStream, void* destVA, const void* srcVA, size_t count,
                       bool probe = false, bool endWindow = false, bool flushNow = false,
                       uint32_t* outTaskId = nullptr)
{
    StreamTask task{};
    task.type = STREAM_TASK_TYPE_DAVID_SDMA;
    RtDavidStarsMemcpySqeT *const sqe = &(task.sqe.davidMemcpySqe);
    sqe->header.type = RT_STARS_SQE_TYPE_SDMA;
    sqe->header.wrCqe = hStream->GetWqeFlag();
    sqe->header.rtStreamId = hStream->GetId();
    sqe->header.taskId = 0;

    sqe->kernelCredit = RT_STARS_DEFAULT_KERNEL_CREDIT_DAVID;
    sqe->opcode = 0U;

    sqe->srcStreamId = 0x1FU; // get sid and ssid from sq, leave 0 here
    sqe->u.strideMode0.dstStreamId =  0x1FU;
    sqe->srcSubStreamId = 1U;
    sqe->u.strideMode0.dstSubStreamId = 1U;
    sqe->vaValid = 0U;
    sqe->ie2  = 0U;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns  = 1U;
    sqe->dns  = 1U;
    sqe->sro  = 0U;
    sqe->dro  = 0U;
    sqe->mapamPartId = 0U;
    sqe->mpamns = 0U;
    sqe->stride = 0U;
    sqe->compEn = 0U;
    sqe->pmg = 0U;
    sqe->qos = 6U;
    sqe->res1 = 0U;
    sqe->res2 = 0U;
    sqe->res3 = 0U;
    sqe->res4 = 0U;

    sqe->d2dOffsetFlag = 0U;
    sqe->u.strideMode0.srcOffsetLow = 0U;
    sqe->u.strideMode0.dstOffsetLow = 0U;
    sqe->u.strideMode0.srcOffsetHigh = 0U;
    sqe->u.strideMode0.dstOffsetHigh = 0U;

    sqe->u.strideMode0.lengthMove = count;
    sqe->u.strideMode0.srcAddrLow =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0x00000000FFFFFFFFU);
    sqe->u.strideMode0.srcAddrHigh = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
    sqe->u.strideMode0.dstAddrLow =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0x00000000FFFFFFFFU);
    sqe->u.strideMode0.dstAddrHigh = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
    return probe ? hStream->SubmitProbe(task, endWindow, flushNow, outTaskId)
                 : hStream->SubmitTasks(task);
}
}  // namespace ock::mf
