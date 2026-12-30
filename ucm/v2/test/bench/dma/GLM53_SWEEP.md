# 苏州 22 · A5 单卡 H2D 单项测试

**当前实验按[根目录 DS.md](../../../../../DS.md) 执行。** 宿主机入口 `run_suzhou22_matrix.py` 负责临时大页和恢复，容器入口 `run_glm53_followup.py` 默认只跑整存取 3 × 4。正式带宽均为单进程，所有引擎每轮更换数据、清空输出并回读校验，初始化和校验在计时区间外。队列分批的中间等待计入提交和总耗时。以 `matrix.csv` 为主表。IPC 和 DPC 是单块功能探针。旧诊断需显式指定。

## 旧版脚本

在仓库根目录运行 `python3 -u ucm/v2/test/bench/dma/run_glm53_sweep.py`。默认 device 0、NUMA 3、CPU 288。需 Linux、Python 3.9+、numactl、g++、含 bisheng 的 CANN 9.3 工具包及匹配的驱动。无需安装 UCM、Mooncake、torch 或 Triton。

- `--dry-run` 只打印矩阵，可在开发机使用。
- `--smoke-only` 只做小规模验证。默认正式执行也包含冒烟。
- 默认 `--suite shared`。通过 `--io-dir` 指定 UCM POSIX 数据所在文件系统上的可写临时目录。执行步骤见[上一轮 DS_SHARED.md](DS_SHARED.md)。
- [旧版双基线](GLM53_DIRECT_H2D.md) 入口保持可用。新旧程序共享 GLM-5.3 布局、数据生成、回读校验与直读核函数。

## 旧版可选诊断 · Layerwise、跨进程、页型与队列

显式指定 `run_glm53_followup.py --suite layer ipc pages queues` 才会运行以下四项。可用 `--suite layer`、`--suite ipc`、`--suite pages`、`--suite queues` 选择子集，或用 `--dry-run` 查看配置。旧脚本仍支持原矩阵。

- 所有正式组使用相同 GLM-5.3 布局，每轮 512 块 × 120 个有效 Tensor，共 3,535,011,840 B。每块有效 6,904,320 B，步长 6,905,856 B。各组独立进程预热 5 轮，正式 20 轮，打乱组间先后顺序，重复 3 次。组带宽取有效总字节除以总墙钟时间，组分位数取三次重复分位数的均值。单层分位数按层类型汇总所有正式样本。
- `layer` 使用现有 Sweep 的 78 次分组，21 层每块 3 IO，57 层每块 1 IO，逐层同步所有 4 流。每轮重排目标块，源地址表预置。计时含目标表构造与上传，层耗时包含提交及完成等待。仅验证传输，不含推理、缓存查找、请求排队和逐块 Event。
- `ipc` 在 aclInit 前 fork，4k-map 传 memfd，fabric 传 HAL V2 句柄，local 传历史普通 HAL 句柄。三个后端都只把导入的设备地址交给 NPU，Peer 用私有影子缓冲区生成期望值做回读校验。每个读路径先单块冒烟，再单独测 512 块 4 流逐 Tensor D2D 或 Kernel。与单进程 direct 参考使用相同地址表、Kernel 和计时边界。D2D 写入以每块一次连续写检查权限，未模拟分散 Dump。chain 另测单块两次往返，申请方 O_DIRECT pwrite、fdatasync、清零、pread，Peer Kernel 加载、D2D 写回新数据，申请方再落盘回读。两个进程的设备资源销毁后才判通过。导入、文件 IO、回读校验与写入都不计入读带宽。
- `pages` 只测 MAPPED。node 3 和容器可用页不足时不改系统配置。4K 与 2M 组的 IPC 额外要求 CPU 可访问，使用旧 Host 探针。页型、物理落点以日志为准。
- `queues` 先做小规模定位。David 比较 4/16/17/18/512 块；UB DMA 比较 1/4/8/16/32/64/512 块，遇到通过到失败的区间时二分第一段。块数改变布局，不能据此断言故障严格单调。原始与 window 各自校验后才进入正式轮。window 仍走原引擎，David 每 1,024 个 SQE 排空，UB DMA 每 120 个 IO 提交并轮询，后者也会改变分片及排序范围。中途等待包含在 Submit 内。队列组每轮完整回读，正式轮计时外更换数据并清空 HBM，诊断日志在带宽轮关闭。未发生 ACL 回退。带宽不含校验耗时，不能代表持续无间隙的吞吐。
- 只用 `means.csv` 排名。每次重复见 `summary.csv`，逐轮计数见 `rounds.csv`，逐层时间见 `layers.csv`。查看 `status.csv` 和原始日志区分资源不足、未通过校验、队列 API 失败和未执行。返回码 0 为全部通过，2 为存在失败，3 为存在跳过且无失败。

## 旧版 shared · 共享内存 × 拷贝引擎

固定 512 个 block 及 GLM-5.3 整存取。Native 与 Ascend C 均使用 4 流，直读固定 blockDim 32、32 KiB 单缓冲。两个硬件引擎使用各自的内部队列，streams=0 表示没有传入外部 ACL 流。各路径均为单提交线程。

| 内存标记 | 分配与注册 | Native | Ascend C | Mooncake UB DMA | David SDMA |
|---|---|---|---|---|---|
| 4k-pin / 2m-pin | memfd + PINNED | 测 | 不测 | 测 | 先探测地址 |
| 4k-map / 2m-map | memfd + MAPPED | 测 | 测 | 测 | 测 |
| 4k-both / 2m-both | memfd + PINNED 和 MAPPED | 测 | 测 | 测 | 测 |
| fabric | HAL VMM Host DDR 2 MiB | 测 | 测 | 测 | 测 |
| malloc | aclrtMallocHost | 仅参考 | 不测 | 不测 | 不测 |

共 27 组，全部通过时 rounds.csv 为 1,620 行，summary.csv 为 81 行，means.csv 为 27 行。另有 host_checks.csv 共 14 行。功能项和带宽项分别运行。任何一项失败均返回 2，并保留其他成功组数据。

- 4k 要求基础页 4 KiB，首次触页前显式 MADV_NOHUGEPAGE。2m 使用 MFD_HUGETLB 和 2 MiB 页。两者均 MAP_SHARED。按实际 smaps、numa_maps 确认，无法观测时标未知。
- fabric 按 [MemFabric 950 路径](https://github.com/Ascend/memfabric_hybrid/blob/004d9317/src/hybm/csrc/mm/hybm_vmm_based_segment.cpp#L147) 调用 halMemCreate，参数 MEM_HOST_SIDE、MEM_HUGE_PAGE_TYPE、MEM_DDR_TYPE。保留本进程 VA，halMemMap 后赋予设备访问权限。NUMA 3 为进程策略，驱动实际落点须单独核对。旧 vmm 组使用 aclrtMallocPhysical，与此组分开。
- david 从 [MemFabric](third_party/memfabric/README.md) 引入 950 的内部 HybmStream 和 David 描述符，源与目的同时连续才合并。memfd 先调用 aclrtHostGetDevicePointer，失败即停止该组，禁止把未映射 Host 指针传给 SDMA。fabric 用已映射的地址。逐段构造类型 11 的 SQE，经 halSqTaskSend 下发。整存取分散目标下每轮期望 61,440 次提交。队列腾空间时的等待在提交阶段，轮末 Synchronize 单列等待。poll 为实际 halSqCqQuery 调用数，与 Mooncake 外层 Poll 的含义不同。
- IPC 在 ACL 初始化前 fork，两个进程分别绑定同一张卡。所有者填充一个 block，接收方通过 SCM_RIGHTS 取得 memfd 并独立映射注册，或经单个接收 PID 授权后导入 Fabric 句柄。校验 CPU 读取、H2D 回读、接收方写回。仅验证单机双进程功能，未覆盖跨卡、统一全局地址空间和多 Rank 并发。
- O_DIRECT 在指定目录创建并立即 unlink 自有临时文件，直接用注册后的 Host 区域 pwrite、fdatasync、清空、pread 一个 6,905,856 B 步长，再做 CPU 和 H2D 回读校验。该项验证文件系统接口兼容性，不能单凭成功断言硬件零拷贝。
- 两项都成功才列为内存候选。对比同一注册参数的页型差异、同一页型的注册参数差异，再看相同内存上的四条路径。功能失败仍显示通过校验的带宽用于诊断。

## 可选 · 上一版五组实验

使用 `--suite memory grid order hal tile` 复测旧矩阵，重复对照只跑一次。以下计数只适用于旧矩阵。

| 选项 | 组内对照数 | 测量方法 |
|---|---:|---|
| memory | 19 | 整存取 4 流，packed、native、direct 按下表组合 |
| grid | 22 | anon 上整存取和逐层各有 1 组 native、10 组 direct。1/4 流 × blockDim 4/8/16/32/48 |
| order | 8 | anon 上两种模式各跑 native、direct 的原序与 Host 地址升序。4 流，direct 的 blockDim 为 32 |
| hal | 10 | anon、malloc、memfd-pin、memfd、huge 各跑 native 和 Mooncake UB DMA。整存取 |
| tile | 4 | anon 整存取 4 流，blockDim 32，32/64 KiB 分片 × 1/2 缓冲。双缓冲在同一 Tensor 内提前读取下一片 |

以上有重复，合并后 51 组。先看同内存、同模式的 native 和 direct。packed 仅衡量整块 H2D 链路速度，不执行最终散射。并发推荐按每个模式达到峰值 95% 的最小 streams × blockDim 计算，这个乘积只代表逻辑并行块数，无法推断实际核占用或并跑收益。

| 标记 | Host 数据内存 | 路径 |
|---|---|---|
| anon | MAP_SHARED 匿名 mmap + RegisterV2(MAPPED)，与旧基线一致 | 三种 |
| memfd / huge | 共享 memfd，前者请求透明大页，后者显式申请 2 MiB HugeTLB。均注册 MAPPED | 三种 |
| memfd-pin / huge-pin | 同上，注册 PINNED，验证 StoreV2 的注册方式 | packed、native |
| malloc | aclrtMallocHost。仅 direct 再注册 MAPPED | 三种 |
| vmm | HOST_NUMA + ACL_DDR_MEM_HUGE，按粒度分配并映射，设置 Host 权限。direct 再设置设备访问权限 | 三种，分别验证 |

分开进程申请内存，日志记录 NUMA、smaps、初始化时间。透明大页是否生效要看日志，不能仅按申请参数下结论。大页不足时禁止更改系统配置或静默改用普通页。VMM 和 HAL 属于能力探测，错误会单独记录。这里不验证跨进程共享或 O_DIRECT。

## 负载与计时

- 512 个 KV block，每块 78 层，按字节为 `[16384,512,83968] × 2 + [16384,512,83968,83968,83968,83968] × 19`，只构造有效 Tensor。每块有效 6,904,320 B，步长 6,905,856 B，每轮有效 3,535,011,840 B。
- Host 块固定打散，目标块逐轮置换，固定种子。native 逐 Tensor 调用 61,440 次 aclrtMemcpyAsync。packed 每块一次共 512 次。direct 按流每批一次 Ascend C AIV Kernel，读 Host 映射地址，写入最终分散的 HBM 位置。
- direct 的源地址与长度表固定，初始化时上传。目标地址每轮重建并上传，共 480 KiB，计入提交。为隔离数据内存变量，新程序所有 direct 组都单独使用 aclrtMallocHost 作目标表暂存。旧版目标表在数据区尾部。两版对比时请标注这点。
- 整存取轮末同步。逐层每层同步，21 层各 1,536 个 Tensor，57 层各 512 个。逐层 direct 单流 78 次启动、4 流 312 次。排序组计入每轮一次的 block 排序时间，78 层共用顺序，按相同置换绑定源和目标。
- 每组先冒烟，再独立启动 3 次，重复之间按固定种子打乱测试顺序。每次先单轮全量回读校验，预热 5 轮，换数据后正式 20 轮，末轮再全量校验。建表、提交、同步均在计时内。初始化、生成目标置换和回读在计时外。记录单提交线程 CPU 时间。等待是各同步窗口的墙钟时间之和，包含轮询，不等于设备纯搬运耗时。

## HAL 口径

取自 [Mooncake 4078338c](https://github.com/kvcache-ai/Mooncake/tree/4078338c11dd930d85921dd5061637056a94b4eb/mooncake-transfer-engine/allocator/ascend_allocator) 的 UbDmaCopyEngine。单调用线程，不创建工作池，保留引擎内置 Host 排序和多队列分片。每轮一次 Submit，Poll 到完成。streams=0 表示由引擎管理内部队列。只要要求回退 ACL 就判为失败，不输出 HAL 带宽。

- wqe_convert 为实际 halAsyncDmaWqeConvert 调用次数，sq_send 为 halSqTaskSend 调用次数。512 是单批转换上限。
- queues 为完成目标数，poll 为外层 Poll 次数。先检查队列提交和全量校验，再对比同内存的 native。
- [引入代码](third_party/mooncake/) 保留原始版权及 [Apache 2.0 许可](third_party/mooncake/LICENSE-APACHE)。本地改动包括用 stderr 替代 glog、内联同版本 Ascend950 型号检查、记录缺失符号及转换与提交次数。没有修改 UCM 生产传输路径。

## 旧矩阵产物

`cases.csv` 为计划，`status.csv` 记录冒烟（repeat=-1）和正式运行状态。某组失败即停止该组后续重复，其他组继续，最终返回 2。完整成功返回 0。所有方案通过时有 3,060 条正式轮次、153 条重复汇总、51 条组均值。查看 `rounds.csv`、`summary.csv`、`means.csv`、`REPORT.md`，后两份只收录三次均通过的组。跨重复带宽按总字节/总时间计算。每轮时间使用 P50、最近秩 P95，组内再对三次分位数求平均。
