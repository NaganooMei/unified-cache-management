# 苏州 22 · GLM-5.3 硬件 DMA 二期实验（David A1/A2/A3 + Mooncake CQE & 多线程）

仅运行本页的 `--dma-v2` 套件。保持推理服务运行，不检查服务健康状态，不执行其他性能实验。设备 0、NUMA 3、主提交核 CPU 288（Mooncake 多线程自动从 NUMA 3 选取 4 / 8 个独立物理核）。容器 `lzx-a5-staging-22`，CANN 9.3.0.P257，需已有 g++、numactl、python3 和 git，无需安装 UCM。记录实际提交号、设备、CANN 和驱动版本。

## 执行

在苏州 22 宿主机的 Bash 下执行。将第一行的值替换为提示词指定的提交号。使用独立工作目录，必要时可用已有本地仓库新建独立 worktree 拉取相同提交。

```bash
rev=REPLACE_WITH_COMMIT
set -eu
c=lzx-a5-staging-22
d=ucm/v2/test/bench/dma
out=$(mktemp -d /home/lzx/ucm-dma-v2-22.XXXXXXXX)
work=$(docker exec "$c" mktemp -d /work/ucm-dma-v2.XXXXXXXX)
echo "out=$out work=$work"
docker exec "$c" git clone -b feat/a5-dma-batch --single-branch https://github.com/NaganooMei/unified-cache-management.git "$work"
docker exec -w "$work" "$c" git checkout --detach "$rev"
docker exec -w "$work" "$c" git rev-parse HEAD
docker cp "$c:$work/$d/run_suzhou22_matrix.py" "$out/run.py"
cd "$out"
pool=/sys/devices/system/node/node3/hugepages/hugepages-2048kB
cat "$pool"/{nr_hugepages,free_hugepages} >before.txt
set +e
python3 -u run.py "$work" --temporary-4g --dma-v2 2>&1 | tee host.log
rc=${PIPESTATUS[0]}
set -e
echo "DMA_V2_RC=$rc" | tee -a host.log
cat "$pool"/{nr_hugepages,free_hugepages} >after.txt
diff -u before.txt after.txt || true
result=$(sed -n 's/^output=\([^ ]*\).*/\1/p' host.log | tail -1)
if [[ "$result" == "$work"/glm53-dma-v2-* ]]; then
    docker cp "$c:$result" .
fi
```

已授权由宿主机脚本在 node 3 临时补足 2,048 个空闲 2 MiB HugeTLB 页，最多增加 4 GiB，完成后恢复原值。权限不足时报告，不改持久配置，不使用其他页型替代。不要强杀宿主机脚本。结束时复核页数与残留测试进程，保留原始日志。若宿主机 SSH 可能断开，使用 tmux。

## 实验内容与口径

固定 `mmap 2 MiB + aclrtHostRegisterV2(PINNED | MAPPED)`，512 blocks × 120 有效 Tensor，3,535,011,840 B/轮。每组先执行 1 轮 trace 诊断验证，通过后再跑 3 次独立重复（每次 5 轮预热 + 20 轮正式，逐轮更换数据、打散目的地址并全量回读校验，校验不计时）。

### 专题 A · David SDMA（全开启每 1,024 SQE 批尾 `wrCqe=1`）
1. **`david-a1-hal-retry-b64`**：HAL 手动建队 + `rc=14 (DRV_ERROR_NO_RESOURCES)` 有界重试 + `headUpdate=0`，每次发送 64 SQE。
2. **`david-a2-hal-head64-b64`**：HAL 手动建队 + `rc=14` 有界重试 + **每 64 条及窗尾置 `headUpdate=1`**，每次发送 64 SQE。
3. **`david-a3-rt-head64-b64`**：**CANN Runtime 创建 SQ**（`aclrtCreateStreamWithConfig` + `rtStreamGetSqid/Cqid`）+ `rc=14` 有界重试 + **每 64 条及窗尾置 `headUpdate=1`**，每次发送 64 SQE。
4. **`david-*-b256`**（门控追加）：若 A1/A2/A3 至少有一组通过全量 3 次重复，选取优先通过的模式（A3 > A2 > A1）追加测试每次发送 256 SQE。

### 专题 B · Mooncake UB DMA（全量 61,440 IO + 严格 CQE 完成判定）
1. **`ub-b1-61440-cqe-t1`**：1 线程（CPU 288），8 分片，开启 `GLM53_UB_CQE=1`（按 CQE 完成数判结束，trace 打印每条 CQE 的 `sqeType/taskId/err`；若仍校验失败，100 ms 后延迟重读并记失败）。
2. **`ub-b2-61440-cqe-t4`**：仅当 B1 通过时执行；4 个 NUMA 3 独立物理核（主线程 288 + 3 个绑核工作线程），8 分片。
3. **`ub-b3-61440-cqe-t8`**：仅当 B1 通过时执行；8 个 NUMA 3 独立物理核（主线程 288 + 7 个绑核工作线程），8 分片。
- 多线程组统计**主线程 + 全部工作线程累计 CPU 时间（`CPU(cum)`）**，同时 `Convert` 记 Phase 1 墙钟时间、`Send` 记 Phase 2 墙钟时间，便于与单核对比加速比与 CPU 成本。

## 交付要求

- 原样回传 `REPORT.md`、`status.csv`、`means.csv`、`summary.csv`、`rounds.csv`、`environment.log` 及全部 `*.log`。
- 重点在汇总中汇报：
  1. **David A1 / A2 / A3 谁能跑通持续回绕**、`rc=14` 重试次数（`Retries`）、失败组的 `david_snapshot` / `david_retry` 诊断行，以及通过后的 `b64 / b256` 真实带宽与提交/CPU 耗时；
  2. **Mooncake B1 开启 CQE 后是否消除 `0xA5` 提前返回**、trace 打印的 CQE `sqeType` 与数量，以及 `t1 / t4 / t8` 的带宽、Convert 耗时与累计 CPU 耗时变化。
- 退出码 2 表示有失败或跳过，仍交付已完成结果；禁止修改实验逻辑或回退 ACL。
