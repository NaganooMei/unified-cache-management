# 苏州 22 · GLM-5.3 硬件 DMA 三期摸顶实验（David A3 多 SQ 并行 + Mooncake 64 blk 多核）

仅运行本页的 `--dma-v3` 套件。保持推理服务运行，不检查服务健康状态，不执行其他性能实验。设备 0、NUMA 3、主提交核 CPU 288（Mooncake 多线程自动从 NUMA 3 选取 4 / 8 个独立物理核）。容器 `lzx-a5-staging-22`，CANN 9.3.0.P257，需已有 g++、numactl、python3 和 git，无需安装 UCM。记录实际提交号、设备、CANN 和驱动版本。

## 执行

在苏州 22 宿主机的 Bash 下执行。将第一行的值替换为提示词指定的提交号。使用独立工作目录，必要时可用已有本地仓库新建独立 worktree 拉取相同提交。

```bash
rev=REPLACE_WITH_COMMIT
set -eu
c=lzx-a5-staging-22
d=ucm/v2/test/bench/dma
out=$(mktemp -d /home/lzx/ucm-dma-v3-22.XXXXXXXX)
work=$(docker exec "$c" mktemp -d /work/ucm-dma-v3.XXXXXXXX)
echo "out=$out work=$work"
docker exec "$c" git clone -b feat/a5-dma-batch --single-branch https://github.com/NaganooMei/unified-cache-management.git "$work"
docker exec -w "$work" "$c" git checkout --detach "$rev"
docker exec -w "$work" "$c" git rev-parse HEAD
docker cp "$c:$work/$d/run_suzhou22_matrix.py" "$out/run.py"
cd "$out"
pool=/sys/devices/system/node/node3/hugepages/hugepages-2048kB
cat "$pool"/{nr_hugepages,free_hugepages} >before.txt
set +e
python3 -u run.py "$work" --temporary-4g --dma-v3 2>&1 | tee host.log
rc=${PIPESTATUS[0]}
set -e
echo "DMA_V3_RC=$rc" | tee -a host.log
cat "$pool"/{nr_hugepages,free_hugepages} >after.txt
diff -u before.txt after.txt || true
result=$(sed -n 's/^output=\([^ ]*\).*/\1/p' host.log | tail -1)
if [[ "$result" == "$work"/glm53-dma-v3-* ]]; then
    docker cp "$c:$result" .
fi
```

已授权由宿主机脚本在 node 3 临时补足 2,048 个空闲 2 MiB HugeTLB 页，最多增加 4 GiB，完成后恢复原值。权限不足时报告，不改持久配置，不使用其他页型替代。不要强杀宿主机脚本。结束时复核页数与残留测试进程，保留原始日志。若宿主机 SSH 可能断开，使用 tmux。

## 实验内容与口径

固定 `mmap 2 MiB + aclrtHostRegisterV2(PINNED | MAPPED)`，512 blocks × 120 有效 Tensor，3,535,011,840 B/轮。每组先执行 1 轮 trace 诊断验证，通过后再跑 3 次独立重复（每次 5 轮预热 + 20 轮正式，逐轮更换数据、打散目的地址并全量回读校验，校验不计时）。

### 专题 A · David SDMA（A3 已验证模式：Runtime SQ + `retry` + `headUpdate=64` + `batch=256`，单核 CPU 288）
1. **`david-a3-q1-b256`**：1 条 Runtime SQ（单 SQ 基线复核，预期 ~22.45 GB/s、60 次 drain / 60 CQE）。
2. **`david-a3-q2-b256`**：2 条并行 Runtime SQ（每波 2×1,024 SQE 并行下发，30 次 drain / 60 CQE）。
3. **`david-a3-q4-b256`**：4 条并行 Runtime SQ（每波 4×1,024 SQE 并行下发，15 次 drain / 60 CQE）。
4. **`david-a3-q8-b256`**：8 条并行 Runtime SQ（前 7 波 8×1,024 + 尾波 8×512 SQE，8 次 drain / 64 CQE）。

### 专题 B · Mooncake UB DMA（已验证安全窗口 `64 blk = 7,680 IO/批`，8 分片 × 960 WQE/shard + 严格 CQE）
1. **`ub-64blk-cqe-t1`**：1 线程（CPU 288），`GLM53_UB_CQE=1`，复核 64 blk 窗口下开启严格 CQE 的单核基线（预期 ~27 GB/s）。
2. **`ub-64blk-cqe-t4`**：4 个 NUMA 3 独立物理核（主线程 288 + 3 个绑核工作线程），并行 `halAsyncDmaWqeConvert` + 8 Jetty。
3. **`ub-64blk-cqe-t8`**：8 个 NUMA 3 独立物理核（主线程 288 + 7 个绑核工作线程），每分片 1 个独立线程并行转换与下发。
- 多线程组统计**主线程 + 全部工作线程累计 CPU 时间（`CPU(cum)`）**，同时 `Convert` 记 Phase 1 墙钟时间、`Send` 记 Phase 2 墙钟时间。

## 交付要求

- 原样回传 `REPORT.md`、`status.csv`、`means.csv`、`summary.csv`、`rounds.csv`、`environment.log` 及全部 `*.log`。
- 重点在汇总中汇报：
  1. **David A3 在 `1 / 2 / 4 / 8` 条并行 SQ 下的带宽扩展曲线**、端到端 P50/P95、`Inner drain`、`Send`、`CPU(cum)` 与 `Retries`；
  2. **Mooncake `64 blk + CQE` 在 `1 / 4 / 8` 核下的带宽扩展曲线**、`Convert` 耗时加速比以及累计 `CPU(cum)` 代价。
- 退出码 2 表示有失败或跳过，仍交付已完成结果；禁止修改实验逻辑或回退 ACL。
