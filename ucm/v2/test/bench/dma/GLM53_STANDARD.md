# A5 GLM-5.3 整存取与逐层 H2D 基准

在 Ascend 950DT 容器内加载 CANN 环境后，从仓库根目录运行。需要 Python 3、g++、CANN 开发头文件和 libacl_rt，版本须支持 aclrtMemcpyBatchAsyncV2。第 5 组还需配套的 torch、torch_npu 和 triton-ascend。脚本自动编译独立 C++17 动态库，无需安装 UCM。

```bash
source /usr/local/Ascend/cann-9.3.0.P257/set_env.sh
python3 -u ucm/v2/test/bench/dma/run_glm53_standard.py --device 0
```

默认 512 blocks、单提交线程、5 轮预热、20 轮正式测量、3 次独立重复。每次重复每组单独启动一个进程，先跑基准，再跑分项打点。两阶段分别预热，首次编译和校验在计时外。可用 `--cases 1 9 6 10` 单独跑同步对照。快速检查可用 `--blocks 8 --warmup 1 --rounds 2 --repeats 1`，小规模结果不能混入标准测试。

## 负载

按历史 GLM-5.3 日志建模。78 层中前 2 层独立，随后 19 次重复“1 层独立 + 3 层共享”。模拟 KV 已命中 Host 内存，跳过后端 IO、调度和推理。每轮有效数据为 512 × 6,904,320 = 3,535,011,840 B。

- 整存取按日志顺序紧凑排列。独立层为 Indexer 16,384 B、Scale 512 B、Attention 83,968 B，共享层仅有 Attention。每个 block 共 120 个 IO，Host 步长 6,905,856 B。
- 逐层按 Attention、Indexer、Scale 排列。共享层后两个槽位地址为 nullptr，跳过拷贝并保持物理偏移。每个 block 跳过 114 个槽位。每层步长为 102,400 B，block 步长为 7,987,200 B。每层所有流完成后再提交下一层。
- Host 使用匿名共享 mmap，预触页后以 aclrtHostRegisterV2 和 ACL_HOST_REG_PINNED 注册整段。失败即报错。无显式大页或 NUMA 交错策略。Host 槽位置乱后固定，HBM 为一片 aclrtMalloc 内存，按 [tensor][block] 划分。每一轮改变目标 block 排列，所有组和打点阶段使用匹配的种子。生成输入 ID 在计时外，按 ID 计算地址和组装 Batch 描述符都在计时内。
- 4 流按逻辑 block 序号取模分配，每流 128 个 block。同一 block 始终在同一条流。所有组均在预热前和正式测量结束后分别回读完整输出，逐字节比较。每轮检查 IO 数、字节数和接口调用次数。

## 标准组

| ID | 模式 | 流 | 每轮提交 | 每轮完成处理 |
|---:|---|---:|---|---|
| 1 | 原生整存取 | 4 | 61,440 次 H2D | 4 次 StreamSync |
| 2 | 整存取 BatchV2 | 1 | 1 批 × 61,440 项 | 1 次 StreamSync |
| 3 | 整存取 BatchV2 | 4 | 4 批 × 15,360 项 | 4 次 StreamSync |
| 4 | 整块 H2D + 逐 tensor D2D | 4 | 512 次 H2D + 61,440 次 D2D | 4 次 StreamSync |
| 5 | 整块 H2D + Triton | 4 | 512 次 H2D + 512 次 Kernel，另有 4 次地址表上传 | 4 次 StreamSync |
| 6 | 原生逐层 | 4 | 61,440 次 H2D | 312 次 StreamSync |
| 7 | 逐层 BatchV2 | 1 | 78 批，每批 1,536 或 512 项 | 78 次 StreamSync |
| 8 | 逐层 BatchV2 | 4 | 312 批，每批 384 或 128 项 | 312 次 StreamSync |
| 9 | 原生整存取 Event 对照 | 4 | 同 1 | 512 次 Record 与 EventSync，另计 Query |
| 10 | 原生逐层 Event 对照 | 4 | 同 6 | 39,936 次 Record 与 EventSync，另计 Query |

原生与逐 tensor D2D 用 aclrtMemcpyAsync，Batch 用 aclrtMemcpyBatchAsyncV2。拒绝超大批次时保留错误码，不拆小、不回退。第 4、5 组每流一块 6,904,320 B 中转区，同流有序复用。第 5 组源地址表和尺寸固定，每轮在计时内重建并上传 480 KiB 目标地址表，每流 120 KiB。表上传、数据 H2D 与 Kernel 在同一条流中依次执行。带宽只计有效 KV 字节。

第 9、10 组预建 512 个 Event，按 block 记录，每轮或每层提交完后按 FIFO 查询队首。未就绪则 yield 后重查，已就绪再 SynchronizeEvent。复用前已全部完成。对照只覆盖 StoreV2 的事件调用模式，不含完整 Reactor、映射表管理、跨层预提交或业务并发。第 9 减 1、第 10 减 6 的差值不能直接外推为端到端服务开销。

## 结果

脚本输出当前目录下的 `glm53-standard-*` 路径。失败组保留日志，其余组继续，最终进程以非零状态报告未完成运行。

- `REPORT.md` 汇总十组结果、两组同步差值、CPU 分段及分层提交时间。
- `means.csv` 对全部重复通过的组求均值。`summary.csv` 保留每次成功重复。单次带宽用总有效字节除以基准轮总时间，延迟取各轮 P50。
- 单组 CSV 中 profile=0 关闭细粒度计时，profile=1 启用。wall 及 submit、wait 使用单调时钟，cpu 为提交线程 CPU 时间，包含用户态和内核态。wait 统计完成处理的墙钟时间，包含轮询和 yield。分段 CPU 为接口或循环耗时，包含计时开销，不表示 NPU 的执行时间。分段 P50 不要求相加等于全程 P50。
- `dst_build_cpu_ms`、`dst_upload_cpu_ms` 和 `dst_upload_wall_ms` 是第 5 组地址表构造及上传提交开销。其他组地址构造见 `build_cpu_ms`。Query 次数随运行变化，基准与打点分开统计。
- 详细命令、版本、编译输出及运行错误见 `environment.log`、`build.log`、各组日志。
