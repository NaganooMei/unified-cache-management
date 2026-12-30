# DS 执行任务 · 苏州 22 · 共享内存与四种 H2D 搬运引擎

在苏州 22 的 `lzx-a5-staging-22` 容器实际执行本次测试。使用 device 0、NUMA 3、CPU 288。不要操作现有推理服务，避开其他压测窗口。只跑本文件指定的 shared 组，本次不扫 blockDim。

## 准备

已经拉到指定 commit 时直接进入该工作区。否则在容器中使用独立目录。

```bash
work=$(mktemp -d /work/ucm-shared.XXXXXXXX)
git clone --single-branch -b feat/a5-dma-batch https://github.com/NaganooMei/unified-cache-management.git "$work"
cd "$work"
git rev-parse HEAD
```

按提示词核对版本。source 容器实际安装的 CANN 9.3.0.P257 的 set_env.sh。确认 python3、numactl、g++、bisheng 可用。无需安装 UCM、Mooncake、MemFabric、Torch 或 Triton。

查看之前苏州 22 的 StoreV1/V2 测试配置和挂载信息，将环境变量 `IO_DIR` 设为 **UCM POSIX 所在本地 SSD 文件系统上已有、可写的测试目录**。优先选同一挂载点的独立临时目录。不可使用 /dev/shm、tmpfs 或容器 overlay 充当本地 SSD。若找不到对应挂载，可在其他可写本地 SSD 目录测试并注明差异。若没有可用 SSD，指定一个不存在的路径让 O_DIRECT 组显式报错，继续其他测试。不改系统大页、驱动、服务或权限。

## 执行

```bash
git rev-parse HEAD
findmnt -T "${IO_DIR:?请先设置 IO_DIR}" -o TARGET,SOURCE,FSTYPE
python3 -u ucm/v2/test/bench/dma/run_glm53_sweep.py --suite shared \
  --device 0 --numa-node 3 --cpu 288 --io-dir "$IO_DIR"
echo "SHARED_RC=$?"
```

脚本自动编译并完成 14 项功能验证、带宽冒烟和 27 组正式对照。每个正式组为 512 blocks、78 层整存取，5 轮预热、20 轮正式，独立重复 3 次。每项独立记录，部分失败返回 2，继续整理其他组。只修编译兼容问题，保存补丁。禁止更换注册参数、传输引擎、内存类型或回退 ACL。尤其保留 PINNED 取映射地址失败和 HAL 缺失符号的原始错误。

## 回报

按 [测试口径](ucm/v2/test/bench/dma/GLM53_SWEEP.md) 整理 Markdown，优先发 7 行内存对照表，列出 IPC、O_DIRECT、Native、Ascend C、Mooncake UB DMA、David SDMA。单位 GB/s，未通过和未测试分开标注。另列 MallocHost 原生参考。再列各路径端到端、提交、等待、CPU P50 及硬件提交次数。重点回答同样注册方式下页型的影响、同样页型下注册方式的影响，以及通过两项功能验证的内存中哪种引擎最快。

附上机器、容器、实际 commit、CANN/驱动、CPU、NUMA、页型、IO_DIR 所在挂载、退出码及失败原因。保留并返回整个 glm53-sweep-* 目录路径，包括 REPORT.md、host_checks.csv、status.csv、cases.csv、means.csv、summary.csv、rounds.csv 和日志。
