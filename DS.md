# DS 执行任务 · 苏州 22 · GLM-5.3 第二轮

在苏州 22 的 `lzx-a5-staging-22` 容器跑以下四项。使用独立工作目录，核对提示词指定的 commit。不要变更推理服务、系统大页、驱动或挂载。无需安装 UCM、Torch、Triton、Mooncake、MemFabric。

## 准备和执行

已在指定提交时跳过 clone。若需拉代码，使用个人仓。

```bash
work=$(mktemp -d /work/ucm-followup.XXXXXXXX)
git clone --single-branch -b feat/a5-dma-batch https://github.com/NaganooMei/unified-cache-management.git "$work" && cd "$work"
git rev-parse HEAD
```

先 source 实际安装的 CANN 9.3.0.P257 的 set_env.sh，确认 python3、g++、bisheng、numactl、findmnt。执行 `mount -t dtfs`、`npu-smi info` 和 `npu-smi info -t topo`。使用 device 0、CPU 288、NUMA 3。选一张可用的不同 NPU，优先同 NUMA，将容器可见卡号填入 PEER。没有第二张可用卡时留空。记录两张卡的逻辑编号及亲和性。

```bash
PEER=''  # 有可用第二张卡时在这里填入编号
extra=()
if [[ -n "$PEER" ]]; then extra=(--peer-device "$PEER"); fi
IO_DIR=/mnt/fs_ucm
if [[ "$(findmnt -n -T "$IO_DIR" -o FSTYPE)" == dtfs && -w "$IO_DIR" ]]; then
    IO_DIR=$(mktemp -d "$IO_DIR/ucm-followup.XXXXXXXX")
fi
python3 -u ucm/v2/test/bench/dma/run_glm53_followup.py --device 0 --numa-node 3 --cpu 288 \
    --io-dir "$IO_DIR" "${extra[@]}"
echo "FOLLOWUP_RC=$?"
```

DPC 优先用 /mnt/fs_ucm 上的独立目录。该挂载不可用时可使用确认属于 UCM 的其他可写 dtfs 目录，记录挂载。没有可用 DPC 时保留原参数，脚本会跳过 DPC。不要改用本地盘。部分失败返回 2，仅有跳过返回 3，全部成功返回 0。失败也要整理其他组。仅允许修编译兼容问题并附补丁，不用旧 shared 套件代替本轮。可用 `--suite layer ipc pages queues` 的子集单独补测。

## 四项结果分别回报

1. **Layerwise**。4K PINNED 原生、4K MAPPED 原生、4K MAPPED Ascend C。512 块，78 层，4 流，每层同步。列全轮 GB/s、P50/P95、提交、等待、线程 CPU，以及单 Tensor 层、三 Tensor 层的 P50/P95。核对每轮 61,440 个 IO、312 次流同步。Kernel 组另有 312 次启动和 312 次目标表上传。
2. **IPC**。4K MAPPED、HAL Fabric V2、HAL 普通句柄分别列同卡和跨卡。区分导入、D2D 读、D2D 写、Kernel 读、DPC 往返。报 512 块 Peer 读取带宽和单进程直读对照。DPC 是申请进程读写一个 block，Peer 通过 Kernel 读及 D2D 写，连续两次变更内容。Peer 不用 CPU 访问导入的数据。写回单独校验 1 和 512 块，不排名带宽。
3. **页型**。报 node 3 HugeTLB 余量、容器限额及 smaps/numa_maps。可用页达到 4 个即做双进程及 DPC 功能检查，达到 1,686 个才交错测 4K/2M MAPPED × Native/Kernel 整存取。资源不足写跳过，不用 THP 替代。
4. **硬件队列**。固定 4K MAPPED，原始 David SDMA 与每 1,024 个 SQE 同步一次的版本对比。原始 Mooncake UB DMA 与每 120 个 IO 提交并等完成的版本对比。不能回退 ACL。保留所有失败，摘录首错阶段、块数、David 内部返回码和 head/tail/CQE、UB 首错位置及转换完成进度。延迟重读匹配仍算失败。仅把 512 块全部 3 次正式重复通过的组列入带宽表。

贴出 Markdown 简表、环境、实际 commit、命令和退出码。保留并回传 `glm53-followup-*` 目录路径，含 REPORT.md、environment.log、status.csv、means.csv、summary.csv、rounds.csv、layers.csv 和全部日志。数据文件按实际成功项生成。

[实验口径](ucm/v2/test/bench/dma/GLM53_SWEEP.md) · [上一轮 shared 任务](ucm/v2/test/bench/dma/DS_SHARED.md)
