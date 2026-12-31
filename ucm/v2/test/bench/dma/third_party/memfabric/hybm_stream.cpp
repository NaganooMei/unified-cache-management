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
// Adapted for UCM's isolated Ascend 950 probe (see README.md).
#include "hybm_stream.h"
#include "probe_hal.h"
#include <acl/acl_rt.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <iostream>
#include <cstdlib>
#include <chrono>
#include <stdexcept>
#include <thread>

#define BM_LOG_INFO(x) do { std::clog << x << std::endl; } while (0)
#define BM_LOG_ERROR(x) BM_LOG_INFO(x)
#define BM_LOG_WARN(x) BM_LOG_INFO(x)
#define BM_ASSERT_LOG_AND_RETURN(cond, msg, result) do { if (!(cond)) { BM_LOG_ERROR(msg); return (result); } } while (0)
#define BM_VALIDATE_RETURN BM_ASSERT_LOG_AND_RETURN

namespace ock {
namespace mf {
constexpr uint32_t UN40 = 40;
constexpr int BM_OK = 0, BM_ERROR = -1, BM_NOT_INITIALIZED = -2;
constexpr int BM_DL_FUNCTION_FAILED = -3, BM_TIMEOUT = -4, BM_INVALID_PARAM = -5;
constexpr int DRV_ERR_NO_RESOURCES = 14;
constexpr int DRV_ERR_WAIT_TIMEOUT = 16;
thread_local size_t davidSends = 0, davidQueries = 0, davidCalls = 0, davidReports = 0, davidRetries = 0;
thread_local double davidSendMs = 0;
using ProbeClock = std::chrono::steady_clock;

HybmStream::HybmStream(uint32_t deviceId, uint32_t prio, uint32_t flags) noexcept
    : deviceId_{deviceId}, prio_{prio}, flags_{flags}
{}

int HybmStream::Initialize() noexcept
{
    uint32_t ssid = 0;
    int32_t ret = 0;

    tsId_ = 0; // 当前仅支持0
    ret = AllocStreamId();
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, ret);

    ret = AllocSqcq(ssid);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, ret);

    ret = AllocLogicCq();
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, ret);

    BM_LOG_INFO("init stream ok, stream:" << streamId_ << " sq:" << sqId_ << " cq:" << cqId_ << " logic:" << logicCq_
                                          << " ssid:" << ssid);
    sqDepth_ = HYBM_SQCQ_DEPTH;
    runtimeSq_ = false;
    runningTaskCount_.store(0L);
    taskList_.resize(sqDepth_);
    inited_ = true;
    return BM_OK;
}

int HybmStream::InitializeRuntime() noexcept
{
    tsId_ = 0;
    constexpr uint32_t kFastFlags = ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC;
    aclrtStream stm = nullptr;
    if (aclrtCreateStreamWithConfig(&stm, 0U, kFastFlags) != ACL_SUCCESS || stm == nullptr) {
        stm = nullptr;
        if (aclrtCreateStreamWithConfig(&stm, 0U, 0U) != ACL_SUCCESS || stm == nullptr) {
            BM_LOG_ERROR("aclrtCreateStreamWithConfig failed");
            return BM_ERROR;
        }
    }
    int32_t stmId = -1;
    if (aclrtStreamGetId(stm, &stmId) != ACL_SUCCESS || stmId < 0 || stmId > UINT16_MAX) {
        BM_LOG_ERROR("aclrtStreamGetId failed");
        (void)aclrtDestroyStream(stm);
        return BM_ERROR;
    }
    uint32_t sq = 0, cq = 0, lcq = 0;
    if (DlHalApi::RtStreamGetSqid(stm, &sq) != 0 || DlHalApi::RtStreamGetCqid(stm, &cq, &lcq) != 0) {
        BM_LOG_ERROR("rtStreamGetSqid/Cqid failed");
        (void)aclrtDestroyStream(stm);
        return BM_ERROR;
    }
    rtStream_ = stm;
    runtimeSq_ = true;
    streamId_ = static_cast<uint32_t>(stmId);
    sqId_ = sq;
    cqId_ = cq;
    logicCq_ = lcq;

    halSqCqQueryInfo depthQ{};
    depthQ.type = DRV_NORMAL_TYPE;
    depthQ.tsId = tsId_;
    depthQ.sqId = sqId_;
    depthQ.prop = DRV_SQCQ_PROP_SQ_DEPTH;
    sqDepth_ = (DlHalApi::HalSqCqQuery(deviceId_, &depthQ) == 0 && depthQ.value[0] > 1U)
                   ? static_cast<uint32_t>(depthQ.value[0])
                   : HYBM_SQCQ_DEPTH;

    halSqCqQueryInfo headQ{};
    headQ.type = DRV_NORMAL_TYPE;
    headQ.tsId = tsId_;
    headQ.sqId = sqId_;
    headQ.prop = DRV_SQCQ_PROP_SQ_HEAD;
    if (DlHalApi::HalSqCqQuery(deviceId_, &headQ) == 0 &&
        (headQ.value[0] & 0xFFFFU) < sqDepth_) {
        sqHead_ = static_cast<uint32_t>(headQ.value[0] & 0xFFFFU);
        sqTail_ = sqHead_;
    }

    BM_LOG_INFO("init runtime stream ok, stream:" << streamId_ << " sq:" << sqId_ << " cq:" << cqId_
                                                  << " logic:" << logicCq_ << " depth:" << sqDepth_
                                                  << " head:" << sqHead_);
    runningTaskCount_.store(0L);
    taskList_.resize(sqDepth_);
    inited_ = true;
    return BM_OK;
}

int32_t HybmStream::AllocStreamId()
{
    if (streamId_ != UINT32_MAX) {
        return BM_OK;
    }

    struct halResourceIdInputInfo resAllocInput{};
    struct halResourceIdOutputInfo resAllocOutput;

    resAllocInput.type = DRV_STREAM_ID;
    resAllocInput.tsId = tsId_;

    auto ret = DlHalApi::HalResourceIdAlloc(deviceId_, &resAllocInput, &resAllocOutput);
    if (ret != 0) {
        BM_LOG_ERROR("alloc stream id failed, ts_id:" << tsId_ << " ret: " << ret);
        return BM_ERROR;
    }

    streamId_ = static_cast<uint32_t>(resAllocOutput.resourceId);
    return BM_OK;
}

int32_t HybmStream::AllocSqcq(uint32_t ssid)
{
    halSqCqInputInfo input{};
    halSqCqOutputInfo output{};
    rtStreamInfoExMsg_t infoEx{};
    StreamAllocInfo *sinfo = (StreamAllocInfo *)input.info;

    input.type = DRV_NORMAL_TYPE;
    input.tsId = tsId_;
    input.sqeSize = 64U;
    input.cqeSize = 32U;
    input.sqeDepth = HYBM_SQCQ_DEPTH;
    input.cqeDepth = HYBM_SQCQ_DEPTH;
    input.grpId = 0;
    input.flag = flags_;
    input.cqId = 0;
    input.sqId = 0;

    sinfo->streamId = streamId_;
    sinfo->priority = 0U;
    sinfo->satMode = 1U;
    sinfo->overflowEn = 0U;
    sinfo->threadDisableFlag = 1U;
    sinfo->shareSqId = UINT32_MAX;
    sinfo->tsSqType = 0U;

    { // Only used on Ascend 950.
        uint64_t stackSize = 72ULL * 64ULL * (RT_KIS_SIMT_WARP_STK_SIZE + RT_KIS_SIMT_DVG_WARP_STK_SIZE)
                             + RT_STK_ALIGN_LEN;
        // 0x700000000920400ULL = (RUNTIME_MODULE_ID=7) << 56 | MEM_DEV | MEM_PAGE_HUGE | MEM_SET_ALIGN_SIZE(9ULL)
        uint64_t drvFlag = 0x700000000920400ULL | deviceId_;
        auto ret = DlHalApi::HalMemAlloc(&stackPtr_, stackSize, drvFlag);
        BM_VALIDATE_RETURN(ret == BM_OK, "alloc stream stack failed, ret:" << ret, BM_ERROR);

        uint64_t devAlignAddr = reinterpret_cast<uint64_t>(stackPtr_);
        devAlignAddr = (devAlignAddr + RT_STK_ALIGN_LEN - 1U) / RT_STK_ALIGN_LEN * RT_STK_ALIGN_LEN;
        infoEx.head.type = 0;
        infoEx.body.kisSimtStkBaseAddrLow = static_cast<uint32_t>(devAlignAddr & 0xFFFFFFFFU);
        infoEx.body.kisSimtStkBaseAddrHigh = static_cast<uint16_t>(devAlignAddr >> UINT32_BIT_NUM);
        infoEx.body.kisSimtWarpStkSize = RT_KIS_SIMT_WARP_STK_SIZE;
        infoEx.body.kisSimtDvgWarpStkSize = RT_KIS_SIMT_DVG_WARP_STK_SIZE;
        infoEx.body.poolId = 0U;
        infoEx.body.poolIdMax = 0U;

        input.ext_info = reinterpret_cast<void *>(&infoEx);
        input.ext_info_len = sizeof(rtStreamInfoExMsg_t);
    }

    auto ret = DlHalApi::HalSqCqAllocate(deviceId_, &input, &output);
    if (ret != 0) {
        BM_LOG_INFO("allocate sq_cq with ts_id:" << tsId_ << " failed: " << ret);
        return ret;
    }

    sqId_ = output.sqId;
    cqId_ = output.cqId;
    return BM_OK;
}

int32_t HybmStream::AllocLogicCq()
{
    halSqCqInputInfo input{};
    halSqCqOutputInfo output{};

    input.type = DRV_LOGIC_TYPE;
    input.tsId = tsId_;
    input.sqeSize = 0U;
    input.cqeSize = static_cast<uint32_t>(sizeof(rtLogicCqReport_t));
    input.sqeDepth = 0U;
    input.cqeDepth = 4096U;
    input.grpId = 0;
    input.flag = 0;
    input.cqId = 65535U;
    input.sqId = 0;
    input.info[0] = streamId_;

    pid_t realTid = syscall(SYS_gettid);
    if (realTid < 0) {
        BM_LOG_ERROR("get real tid failed " << realTid);
        return BM_ERROR;
    }
    input.info[1] = static_cast<uint32_t>(realTid);

    auto ret = DlHalApi::HalSqCqAllocate(deviceId_, &input, &output);
    if (ret != 0) {
        BM_LOG_INFO("allocate logic cq with ts_id:" << tsId_ << " failed: " << ret);
        return ret;
    }
    logicCq_ = output.cqId;

    struct halResourceIdInputInfo in = {};
    in.type = DRV_STREAM_ID;
    in.tsId = tsId_;
    in.resourceId = streamId_;
    in.res[1U] = 0;

    struct halResourceConfigInfo configInfo = {};
    configInfo.prop = DRV_STREAM_BIND_LOGIC_CQ;
    configInfo.value[0U] = logicCq_; // res[0]: logicCqId

    ret = DlHalApi::HalResourceConfig(deviceId_, &in, &configInfo);
    if (ret != 0) {
        BM_LOG_INFO("bind logic cq with ts_id:" << tsId_ << " failed: " << ret);
        halSqCqFreeInfo freeInfo{};
        freeInfo.type = DRV_LOGIC_TYPE;
        freeInfo.tsId = tsId_;
        freeInfo.sqId = output.sqId;
        freeInfo.cqId = output.cqId;
        DlHalApi::HalSqCqFree(deviceId_, &freeInfo);
        return ret;
    }
    return BM_OK;
}

void HybmStream::Destroy()
{
    if (!inited_.load()) {
        return;
    }

    if (runtimeSq_) {
        if (rtStream_ != nullptr) {
            (void)aclrtStreamAbort(static_cast<aclrtStream>(rtStream_));
            (void)aclrtDestroyStream(static_cast<aclrtStream>(rtStream_));
            rtStream_ = nullptr;
        }
        runtimeSq_ = false;
        tsId_ = std::numeric_limits<uint32_t>::max();
        sqId_ = 0;
        cqId_ = 0;
        logicCq_ = 0;
        streamId_ = UINT32_MAX;
        inited_ = false;
        return;
    }

    halSqCqFreeInfo info{};
    info.type = DRV_NORMAL_TYPE;
    info.tsId = tsId_;
    info.sqId = sqId_;
    info.cqId = cqId_;
    info.flag = 0;

    auto ret = DlHalApi::HalSqCqFree(deviceId_, &info);
    if (ret != 0) {
        BM_LOG_WARN("free sq_cq failed: " << ret);
        return;
    }

    struct halResourceIdInputInfo resFreeInput{};
    resFreeInput.type = DRV_STREAM_ID;
    resFreeInput.tsId = tsId_;
    resFreeInput.resourceId = streamId_;
    resFreeInput.res[1U] = 0U;
    ret = DlHalApi::HalResourceIdFree(deviceId_, &resFreeInput);
    if (ret != 0) {
        BM_LOG_ERROR("free stream id failed: " << ret);
        return;
    }

    if (stackPtr_ != nullptr) {
        DlHalApi::HalMemFree(stackPtr_);
        stackPtr_ = nullptr;
    }

    tsId_ = std::numeric_limits<uint32_t>::max();
    sqId_ = 0;
    cqId_ = 0;
    streamId_ = UINT32_MAX;
    inited_ = false;
}

void HybmStream::Snapshot(const char *phase) const
{
    // CQE_STATUS is read-clear. Leave it exclusively to Synchronize.
    auto read = [&](drvSqCqPropType_t prop) -> int64_t {
        halSqCqQueryInfo q{};
        q.type = DRV_NORMAL_TYPE;
        q.tsId = tsId_;
        q.sqId = sqId_;
        q.prop = prop;
        const auto rc = DlHalApi::HalSqCqQuery(deviceId_, &q);
        if (rc) {
            BM_LOG_WARN("david_prop_error prop=" << prop << " rc=" << rc);
            return -1;
        }
        return q.value[0];
    };
    const auto depth = read(DRV_SQCQ_PROP_SQ_DEPTH);
    const auto head = read(DRV_SQCQ_PROP_SQ_HEAD);
    const auto tail = read(DRV_SQCQ_PROP_SQ_TAIL);
    BM_LOG_INFO("david_snapshot phase=" << phase << " sq=" << sqId_ << " stream=" << streamId_
                << " submitted=" << davidSends << " calls=" << davidCalls << " depth=" << depth
                << " hw_head=" << head << " hw_tail=" << tail << " sw_head=" << sqHead_
                << " sw_tail=" << sqTail_ << " reports=" << davidReports);
}

void HybmStream::ConfigureProbe(uint32_t batch, bool cqe, bool trace, bool retryNoRes,
                                uint32_t headUpdateEvery)
{
    if (batch != 1 && batch != 64 && batch != 256) { throw std::invalid_argument("David batch"); }
    static_assert(sizeof(rtStarsSqe_t) == 64);
    descriptors_.resize(sqDepth_);
    batch_ = batch;
    requireCqe_ = cqe;
    trace_ = trace;
    retryNoRes_ = retryNoRes;
    headUpdateEvery_ = headUpdateEvery;
    allocSeq_ = 0;
    Snapshot("init");
}

int HybmStream::SubmitProbe(const StreamTask &task, bool endWindow, bool flushNow,
                            uint32_t *outTaskId) noexcept
{
    // The surrounding StreamTask includes a type tag. Only the 64-byte SQEs
    // are contiguous in the send buffer. Never span the ring boundary.
    if (!inited_ || !batch_ || sqTail_ + buffered_ >= sqDepth_) { return BM_ERROR; }
    const uint32_t id = sqTail_ + buffered_;
    if ((id + 1U) % sqDepth_ == sqHead_) { return BM_ERROR; }
    if (outTaskId != nullptr) { *outTaskId = id; }
    auto &slot = descriptors_[id].davidMemcpySqe;
    slot = task.sqe.davidMemcpySqe;
    slot.header.taskId = static_cast<uint16_t>(id);
    slot.header.wrCqe = (requireCqe_ && endWindow) ? 1U : 0U;
    ++allocSeq_;
    slot.header.headUpdate =
        (headUpdateEvery_ && ((allocSeq_ % headUpdateEvery_) == 0U || endWindow || flushNow))
            ? 1U
            : 0U;
    ++buffered_;
    if (buffered_ < batch_ && !endWindow && !flushNow && id + 1U < sqDepth_) { return BM_OK; }

    halTaskSendInfo info{};
    info.type = DRV_NORMAL_TYPE;
    info.tsId = tsId_;
    info.sqId = sqId_;
    info.sqe_addr = reinterpret_cast<uint8_t *>(&descriptors_[sqTail_]);
    info.sqe_num = buffered_;
    const auto start = ProbeClock::now();
    int rc = DlHalApi::HalSqTaskSend(deviceId_, &info);
    if (rc == DRV_ERR_NO_RESOURCES && retryNoRes_) {
        constexpr uint32_t kMaxNoResRetries = 100000U;
        uint32_t localRetries = 0U;
        while (rc == DRV_ERR_NO_RESOURCES && localRetries < kMaxNoResRetries) {
            ++localRetries;
            ++davidRetries;
            if (localRetries <= 256U) {
                std::this_thread::yield();
            } else {
                usleep(1U);
            }
            rc = DlHalApi::HalSqTaskSend(deviceId_, &info);
        }
        if (trace_ || rc != 0) {
            BM_LOG_INFO("david_retry first=" << sqTail_ << " count=" << buffered_
                        << " retries=" << localRetries << " rc=" << rc);
        }
        if (rc != 0) { Snapshot("retry_timeout"); }
    }
    davidSendMs += std::chrono::duration<double, std::milli>(ProbeClock::now() - start).count();
    ++davidCalls;
    if (rc || (trace_ && (sqTail_ < 2 || endWindow || id + 3 >= sqDepth_ || info.pos != sqTail_))) {
        BM_LOG_INFO("david_send first=" << sqTail_ << " count=" << buffered_ << " pos=" << info.pos
                    << " last=" << id << " wrCqe=" << unsigned(slot.header.wrCqe)
                    << " headUpd=" << unsigned(slot.header.headUpdate) << " rc=" << rc);
    }
    if (rc) { return BM_DL_FUNCTION_FAILED; }
    davidSends += buffered_;
    const uint32_t basePos = info.pos < sqDepth_ ? info.pos : sqTail_;
    sqTail_ = (basePos + buffered_) % sqDepth_;
    buffered_ = 0;
    return BM_OK;
}

int32_t HybmStream::SubmitTasks(const StreamTask &tasks) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(inited_, "stream not init!", BM_NOT_INITIALIZED);
    int ret = 0;
    if ((sqTail_ + UN40) % HYBM_SQCQ_DEPTH == sqHead_) {
        const auto oldHead = sqHead_;
        ret = Synchronize(sqHead_);
        if (ret || std::getenv("GLM53_TRACE")) {
            BM_LOG_INFO("david_internal_sync send=" << davidSends + 1 << " old_head=" << oldHead
                        << " head=" << sqHead_ << " tail=" << sqTail_ << " ret=" << ret);
        }
        if (ret) { return ret; }
    }

    BM_ASSERT_LOG_AND_RETURN(((sqTail_ + 1U) % HYBM_SQCQ_DEPTH != sqHead_), "stream if full!", BM_NOT_INITIALIZED);
    uint32_t taskId = sqTail_;
    sqTail_ = (sqTail_ + 1U) % HYBM_SQCQ_DEPTH;

    taskList_[taskId] = tasks;
    taskList_[taskId].sqe.davidMemcpySqe.header.taskId = taskId;

    halTaskSendInfo info{};
    info.type = DRV_NORMAL_TYPE;
    info.sqe_addr = (uint8_t *)(ptrdiff_t)(const void *)&(taskList_[taskId].sqe);
    info.sqe_num = 1U;
    info.tsId = tsId_;
    info.sqId = sqId_;

    ++davidSends;
    ret = DlHalApi::HalSqTaskSend(deviceId_, &info);
    if (ret != 0) {
        BM_LOG_ERROR("SQ send task failed: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    return BM_OK;
}

int HybmStream::GetCqeStatus()
{
    struct halSqCqQueryInfo queryInfoIn = {};
    queryInfoIn.type = DRV_NORMAL_TYPE;
    queryInfoIn.tsId = tsId_;
    queryInfoIn.sqId = sqId_;
    queryInfoIn.cqId = 0U;
    queryInfoIn.prop = DRV_SQCQ_PROP_SQ_CQE_STATUS;

    ++davidQueries;
    auto ret = DlHalApi::HalSqCqQuery(deviceId_, &queryInfoIn);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "HalSqCqQuery failed! ret:" << ret, -1);
    return (queryInfoIn.value[0] != 0U);
}

int32_t HybmStream::GetSqHead(uint32_t &head)
{
    struct halSqCqQueryInfo queryInfoIn = {};
    queryInfoIn.type = DRV_NORMAL_TYPE;
    queryInfoIn.tsId = tsId_;
    queryInfoIn.sqId = sqId_;
    queryInfoIn.cqId = 0U;
    queryInfoIn.prop = DRV_SQCQ_PROP_SQ_HEAD;

    ++davidQueries;
    auto ret = DlHalApi::HalSqCqQuery(deviceId_, &queryInfoIn);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "HalSqCqQuery failed! ret:" << ret, BM_ERROR);
    head = static_cast<uint16_t>(queryInfoIn.value[0] & 0xFFFFU);
    return (head != 0xffff ? BM_OK : BM_ERROR);
}

static constexpr auto SDMA_CQE_ERROR_MAX = 16;

static std::string GetCqeErrorStr(rtLogicCqReport_t &cqe)
{
    static std::string sdmaCqeError[] = {
        "normal",                                     // 0
        "read response error or sqe invalid opcode",  // 1
        "bit ecc",                                    // 2
        "transfer page error, smmu return terminate", // 3
        "meeting TLBI",                               // 4
        "non safe access",                            // 5
        "DAW, MSD or address error",                  // 6
        "operation fail",                             // 7
        "sdma move DDRC ERROR",                       // 8
        "sdma move COMPERR ERROR",                    // 9
        "sdma move COMPDATAERR ERROR",                // 10
        "reduce overflow",                            // 11
        "reduce float infinity",                      // 12
        "reduce source data NaN",                     // 13
        "reduce dest data NaN",                       // 14
        "reduce both source and dest data NaN",       // 15
        "data is not equal"                           // 16
    };

    if (cqe.sqeType == RT_STARS_SQE_TYPE_SDMA) {
        if (cqe.errorCode <= SDMA_CQE_ERROR_MAX) {
            return sdmaCqeError[cqe.errorCode];
        }
    }

    return "unknown";
}

int32_t HybmStream::ReceiveCqe(uint32_t &lastTask)
{
    int32_t retFlag = BM_OK;
    while (true) {
        halReportRecvInfo info{};
        rtLogicCqReport_t reportInfo[RT_MILAN_MAX_QUERY_CQE_NUM] = {};
        info.type = DRV_LOGIC_TYPE;
        info.tsId = tsId_;
        info.cqId = logicCq_;
        info.timeout = 0;
        info.cqe_addr = reinterpret_cast<uint8_t *>(reportInfo);
        info.cqe_num = RT_MILAN_MAX_QUERY_CQE_NUM;
        info.stream_id = streamId_;
        info.task_id = UINT16_MAX;
        info.report_cqe_num = RT_MILAN_MAX_QUERY_CQE_NUM;
        auto ret = DlHalApi::HalCqReportRecv(deviceId_, &info);
        if (ret == DRV_ERR_WAIT_TIMEOUT) {
            break;
        }
        if (ret != 0) {
            BM_LOG_ERROR("HalCqReportRecv failed: " << ret);
            return BM_DL_FUNCTION_FAILED;
        }
        if (info.report_cqe_num > RT_MILAN_MAX_QUERY_CQE_NUM) {
            BM_LOG_ERROR("Invalid report_cqe_num");
            return BM_INVALID_PARAM;
        }

        for (uint32_t idx = 0; idx < info.report_cqe_num; idx++) {
            lastTask = reportInfo[idx].taskId;
            ++davidReports;
            if (trace_) {
                BM_LOG_INFO("david_cqe task=" << lastTask << " stream=" << reportInfo[idx].streamId
                            << " error=" << reportInfo[idx].errorCode);
            }
            if (requireCqe_ && (reportInfo[idx].streamId != streamId_ ||
                                lastTask != (sqTail_ + sqDepth_ - 1U) % sqDepth_)) {
                BM_LOG_ERROR("unexpected window CQE task=" << lastTask
                             << " expected_task=" << ((sqTail_ + sqDepth_ - 1U) % sqDepth_)
                             << " cqe_stream=" << reportInfo[idx].streamId
                             << " expected_stream=" << streamId_ << " sq=" << sqId_);
                retFlag = BM_ERROR;
            }
            if (reportInfo[idx].errorCode != 0) {
                BM_LOG_ERROR("task exec failed, stream:"
                             << reportInfo[idx].streamId
                             << " sqeType:" << static_cast<uint32_t>(reportInfo[idx].sqeType)
                             << " cqeErrorCode:" << reportInfo[idx].errorCode << "(" << GetCqeErrorStr(reportInfo[idx])
                             << ") cqeErrorType:" << static_cast<uint32_t>(reportInfo[idx].errorType));
                retFlag = BM_ERROR;
            }
        }


        if (info.report_cqe_num == 0 || requireCqe_) {
            break;
        }
    }
    return retFlag;
}

int HybmStream::Synchronize(uint32_t task) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(inited_, "stream not init!", BM_NOT_INITIALIZED);
    if (buffered_) { return BM_INVALID_PARAM; }
    const int MAX_RETRY = batch_ ? 100000 : 1000000;
    int retry = 0;
    int ret = BM_OK;
    while (sqHead_ != sqTail_ && TaskInRange(task) && retry < MAX_RETRY) {
        uint32_t head = UINT16_MAX;
        ret = GetSqHead(head);
        BM_ASSERT_LOG_AND_RETURN(ret == 0, "GetSqHead failed! ret:" << ret, ret);
        BM_ASSERT_LOG_AND_RETURN(head < sqDepth_, "GetSqHead invalid! head:" << head, BM_ERROR);

        const int status = GetCqeStatus();
        if ((retry == 0 || retry == MAX_RETRY - 1) && std::getenv("GLM53_TRACE")) {
            BM_LOG_INFO("david_query task=" << task << " hw_head=" << head << " sw_head=" << sqHead_
                        << " tail=" << sqTail_ << " cqe=" << status << " retry=" << retry);
        }
        if (status < 0) { return BM_ERROR; }
        if (!status && !(requireCqe_ && head == sqTail_)) { // Probe with wrCqe must observe the matching report, even if SQ is empty.
            while (!requireCqe_ && sqHead_ != head) {
                sqHead_ = (sqHead_ + 1U) % sqDepth_;
            }
        } else {
            uint32_t lastTask = UINT16_MAX;
            ret = ReceiveCqe(lastTask);
            if (lastTask != UINT16_MAX && lastTask >= sqDepth_) {
                BM_LOG_ERROR("invalid CQ task=" << lastTask << " head=" << sqHead_ << " tail=" << sqTail_);
                return BM_ERROR;
            }
            if (lastTask != UINT16_MAX) {
                sqHead_ = (lastTask + 1U) % sqDepth_;
            }
            BM_ASSERT_LOG_AND_RETURN(ret == 0, "ReceiveCqe failed! ret:" << ret, ret);
        }
        retry++;
        usleep(1U);
    }

    if (retry >= MAX_RETRY && sqHead_ != sqTail_ && TaskInRange(task)) {
        BM_LOG_ERROR("david_timeout task=" << task << " head=" << sqHead_ << " tail=" << sqTail_);
        return BM_TIMEOUT;
    }
    return ret;
}

int HybmStream::PollBlockCqes(std::vector<uint32_t> &outTasks) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(inited_, "stream not init!", BM_NOT_INITIALIZED);
    if (buffered_) { return BM_INVALID_PARAM; }
    halReportRecvInfo info{};
    rtLogicCqReport_t reportInfo[RT_MILAN_MAX_QUERY_CQE_NUM] = {};
    info.type = DRV_LOGIC_TYPE;
    info.tsId = tsId_;
    info.cqId = logicCq_;
    info.timeout = 0;
    info.cqe_addr = reinterpret_cast<uint8_t *>(reportInfo);
    info.cqe_num = RT_MILAN_MAX_QUERY_CQE_NUM;
    info.stream_id = streamId_;
    info.task_id = UINT16_MAX;
    info.report_cqe_num = RT_MILAN_MAX_QUERY_CQE_NUM;
    ++davidQueries;
    const auto ret = DlHalApi::HalCqReportRecv(deviceId_, &info);
    if (ret == DRV_ERR_WAIT_TIMEOUT) {
        return BM_OK;
    }
    if (ret != 0) {
        BM_LOG_ERROR("HalCqReportRecv(perblk) failed: " << ret << " sq=" << sqId_);
        return BM_DL_FUNCTION_FAILED;
    }
    if (info.report_cqe_num > RT_MILAN_MAX_QUERY_CQE_NUM) {
        BM_LOG_ERROR("Invalid report_cqe_num=" << info.report_cqe_num << " sq=" << sqId_);
        return BM_INVALID_PARAM;
    }
    int32_t retFlag = BM_OK;
    for (uint32_t idx = 0; idx < info.report_cqe_num; ++idx) {
        const uint32_t tid = reportInfo[idx].taskId;
        ++davidReports;
        if (reportInfo[idx].streamId != streamId_ || tid >= sqDepth_) {
            BM_LOG_ERROR("unexpected per-block CQE task=" << tid << " depth=" << sqDepth_
                         << " cqe_stream=" << reportInfo[idx].streamId
                         << " expected_stream=" << streamId_ << " sq=" << sqId_);
            retFlag = BM_ERROR;
        }
        if (reportInfo[idx].errorCode != 0) {
            BM_LOG_ERROR("per-block CQE error stream=" << reportInfo[idx].streamId
                         << " task=" << tid << " sqeType="
                         << static_cast<uint32_t>(reportInfo[idx].sqeType)
                         << " err=" << reportInfo[idx].errorCode << "("
                         << GetCqeErrorStr(reportInfo[idx]) << ")");
            retFlag = BM_ERROR;
        }
        if (tid < sqDepth_) {
            sqHead_ = (tid + 1U) % sqDepth_;
            outTasks.push_back(tid);
        }
    }
    return retFlag;
}
} // namespace mf
} // namespace ock