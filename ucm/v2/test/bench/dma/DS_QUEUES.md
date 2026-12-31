# 苏州 22 · GLM-5.3 整存取硬件队列实验

仅运行本页的 `--queues` 套件。保持推理服务运行，不检查服务健康状态，不执行其他性能实验。设备 0、CPU 288、NUMA 3、单提交线程。容器 `lzx-a5-staging-22`，CANN 9.3.0.P257，需已有 g++、numactl、python3 和 git，无需安装 UCM。记录实际提交号、设备、CANN 和驱动版本。

## 执行

在苏州 22 宿主机的 Bash 下执行。将第一行的值替换为提示词指定的提交号。使用独立工作目录，必要时可用已有本地仓库新建独立 worktree 拉取相同提交。

```bash
rev=REPLACE_WITH_COMMIT
set -eu
c=lzx-a5-staging-22
d=ucm/v2/test/bench/dma
out=$(mktemp -d /home/lzx/ucm-queues-22.XXXXXXXX)
work=$(docker exec "$c" mktemp -d /work/ucm-queues.XXXXXXXX)
echo "out=$out work=$work"
docker exec "$c" git clone -b feat/a5-dma-batch --single-branch https://github.com/NaganooMei/unified-cache-management.git "$work"
docker exec -w "$work" "$c" git checkout --detach "$rev"
docker exec -w "$work" "$c" git rev-parse HEAD
docker cp "$c:$work/$d/run_suzhou22_matrix.py" "$out/run.py"
cd "$out"
pool=/sys/devices/system/node/node3/hugepages/hugepages-2048kB
cat "$pool"/{nr_hugepages,free_hugepages} >before.txt
set +e
python3 -u run.py "$work" --temporary-4g --queues 2>&1 | tee host.log
rc=${PIPESTATUS[0]}
set -e
echo "QUEUES_RC=$rc" | tee -a host.log
cat "$pool"/{nr_hugepages,free_hugepages} >after.txt
diff -u before.txt after.txt || true
result=$(sed -n 's/^output=\([^ ]*\).*/\1/p' host.log | tail -1)
if [[ "$result" == "$work"/glm53-queues-* ]]; then
    docker cp "$c:$result" .
fi
```

已授权由宿主机脚本在 node 3 临时补足 2,048 个空闲 2 MiB HugeTLB 页，最多增加 4 GiB，完成后恢复原值。权限不足时报告，不改持久配置，不使用其他页型替代。不要强杀宿主机脚本。结束时复核页数与残留测试进程，保留原始日志。若宿主机 SSH 可能断开，使用 tmux。

## 口径与交付

- 固定 `mmap 2 MiB + aclrtHostRegisterV2(PINNED | MAPPED)`，512 blocks × 120 有效 Tensor，3,535,011,840 B/轮。每组独立 trace 验证后再跑 3 次，每次 5 轮预热、20 轮正式，逐轮更换数据、打散目的地址并回读校验。校验不计时。分项计时开启，正式轮关闭详细 trace。
- Mooncake UB DMA 依次每 120、480、1,920、7,680、61,440 个 IO 同步。报告带宽、总 P50/P95、线程 CPU、提交、Convert、Send、队列容量慢路径、窗口间 Drain、其他提交、末次等待和各调用次数。提交包括窗口间等待。各项单独取中位数后不要求精确相加。失败时给出首错、100 ms 后重读、Jetty 深度和 WQE 数。延迟恢复仍记失败。
- David SDMA 每个边界使用新进程，分别测试默认模式与同步窗口末条 wrCqe=1。仅同步第 1,024 条和该组终点，校验已提交数据及未提交区域。按 1,024 / 2,047 / 2,048 / 2,049 列出返回结果、pos、深度、硬件 Head / Tail、软件 Head / Tail、CQE 与错误码。单次同步最多 10 万次轮询。诊断读属性失败时对应值 -1，不推断硬件状态。
- 只有至少一种模式通过全部四个边界，才固定通过的模式（优先默认）比较每次发送 1 / 64 / 256 个连续 SQE，每 1,024 个 SQE 同步。批量和同步窗口是两个独立参数。
- 原样回传 REPORT.md、status.csv、means.csv、summary.csv、rounds.csv、环境与所有日志。仅完整通过 3 次重复的组进入 means.csv。退出码 2 表示有失败或跳过，仍交付已完成结果。禁止改源码、切换 ACL 兜底或只保留成功组。
