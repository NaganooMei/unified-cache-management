# DS · 苏州 22 · GLM-5.3 整存取 3 × 4

只跑本页的一张表。固定 512 blocks、78 层、61,440 个有效 Tensor，整存取。预热 5 轮，正式 20 轮 × 3 次，完整通过应有 12 组、36 次重复、720 条正式样本。IPC 和 DPC 只验证功能。不要跑旧 shared、layer、queues 等套件。

## 执行

在苏州 22 宿主机运行。容器为 lzx-a5-staging-22。在容器内用独立目录拉取个人仓 `https://github.com/NaganooMei/unified-cache-management.git` 的 `feat/a5-dma-batch`，检出提示词指定的 commit。无需安装 UCM。确认 CANN 9.3.0.P257 的 set_env.sh 路径，以及 g++、bisheng、numactl、python3 和 findmnt 可用。

通过 `mount -t dtfs` 核对 /mnt/fs_ucm。通过 `npu-smi info` 和 `npu-smi info -t topo` 选一张可用的 Peer 卡，优先同 NUMA。主测 device 0、NUMA 3、CPU 288。下面在宿主机 Bash 执行，WORK 填容器内仓库绝对路径，PEER 填确认可用的容器卡号。无第二张可用卡时删掉 --peer-device 及其值。

```bash
C=lzx-a5-staging-22
WORK=/work/ucm-matrix-22
PEER=1
RUN=$(mktemp -d)
docker cp "$C:$WORK/ucm/v2/test/bench/dma/run_suzhou22_matrix.py" "$RUN/run.py" || exit 1
python3 "$RUN/run.py" "$WORK" --temporary-4g --peer-device "$PEER" \
    --io-dir /mnt/fs_ucm --set-env /usr/local/Ascend/cann-9.3.0.P257/set_env.sh \
    2>&1 | tee "$RUN/host.log"
echo "MATRIX_RC=${PIPESTATUS[0]} HOST_LOG=$RUN/host.log"
```

**已授权临时开启大页。** 限苏州 22 的 node 3，2 MiB HugeTLB 空闲池补至 2,048 页，最多新增 4 GiB。使用已有宿主机管理权限。脚本先记原值，按需直接写或用 sudo -n tee 写该节点计数，运行容器后在 finally 中恢复并核对。保留 host.log，检查 before、reserved、restored。已有充足大页时不改配置。若实际权限不足，请用已有授权的管理员环境运行。实际可用不足 1,686 页时保留跳过原因，不能换 THP。异常退出后核对原值，有其他任务同时改动时报告冲突。禁止改全局大页、持久配置、驱动、挂载，禁止清缓存、重启或操作现有推理服务。

## 回报

直接贴 `glm53-followup-*/REPORT.md` 的一张表。三行内存为 mmap 4 KiB + BOTH、mmap 2 MiB + BOTH、HAL VMM Fabric，四列带宽为 aclrtMemcpyAsync、Ascend C、Mooncake UB DMA、David SDMA。BOTH 固定 PINNED 与 MAPPED。前两列 4 流，Kernel blockDim 32。后两列保留各自硬件队列，分别每 120 个 IO、每 1,024 个 SQE 等待一次。失败保留原始报错，禁止回退或替换实现。

同卡和跨卡 IPC 只测 Peer Kernel 读与 D2D 写。DPC O_DIRECT 由申请进程单独验证。单进程带宽不代表跨卡带宽。只对功能通过的行给出候选建议。附实际 commit、Peer、挂载、node 3 大页前后值、退出码和首错摘要。保留整个结果目录和 host.log。返回 2 表示有失败，3 表示有跳过，均继续整理。
