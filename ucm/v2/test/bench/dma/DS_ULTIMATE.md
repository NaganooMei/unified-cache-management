# 苏州 22 · GLM-5.3 终极对称对照实验（整存取 + Layerwise，统一计时口径）

仅运行本页的 `--ultimate` 套件（7 方案 × 2 模式 = 14 组）。保持推理服务运行，不检查服务健康状态，不执行其他性能实验。设备 0、NUMA 3、单提交核 CPU 288。容器 `lzx-a5-staging-22`，CANN 9.3.0.P257，需已有 g++、bisheng、numactl、python3 和 git，无需安装 UCM。记录实际提交号、设备、CANN 和驱动版本。

## 执行

在苏州 22 宿主机的 Bash 下执行。将第一行的值替换为提示词指定的提交号。使用独立工作目录，必要时可用已有本地仓库新建独立 worktree 拉取相同提交。

```bash
rev=REPLACE_WITH_COMMIT
set -eu
c=lzx-a5-staging-22
d=ucm/v2/test/bench/dma
out=$(mktemp -d /home/lzx/ucm-ultimate-22.XXXXXXXX)
work=$(docker exec "$c" mktemp -d /work/ucm-ultimate.XXXXXXXX)
echo "out=$out work=$work"
docker exec "$c" git clone -b feat/a5-dma-batch --single-branch https://github.com/NaganooMei/unified-cache-management.git "$work"
docker exec -w "$work" "$c" git checkout --detach "$rev"
docker exec -w "$work" "$c" git rev-parse HEAD
docker cp "$c:$work/$d/run_suzhou22_matrix.py" "$out/run.py"
cd "$out"
pool=/sys/devices/system/node/node3/hugepages/hugepages-2048kB
cat "$pool"/{nr_hugepages,free_hugepages} >before.txt
set +e
python3 -u run.py "$work" --temporary-4g --ultimate 2>&1 | tee host.log
rc=${PIPESTATUS[0]}
set -e
echo "ULTIMATE_RC=$rc" | tee -a host.log
cat "$pool"/{nr_hugepages,free_hugepages} >after.txt
diff -u before.txt after.txt || true
result=$(sed -n 's/^output=\([^ ]*\).*/\1/p' host.log | tail -1)
if [[ "$result" == "$work"/glm53-ultimate-* ]]; then
    docker cp "$c:$result" .
fi
```

已授权由宿主机脚本在 node 3 临时补足 2,048 个空闲 2 MiB HugeTLB 页，最多增加 4 GiB，完成后恢复原值。权限不足时报告，不改持久配置，不使用其他页型替代。不要强杀宿主机脚本。结束时复核页数与残留测试进程，保留原始日志。若宿主机 SSH 可能断开，使用 tmux。

## 实验内容与统一统计口径

固定 `mmap 2 MiB + aclrtHostRegisterV2(PINNED | MAPPED)`，512 blocks × 78 层 = 61,440 有效 Tensor，3,535,011,840 B/轮。每组先执行 1 轮 trace 诊断验证，通过后再跑 3 次独立重复（每次 5 轮预热 + 20 轮正式，逐轮更换数据、打散目的地址并全量逐字节校验，校验不计时）。

### 7 组对称方案 × 2 种模式（Whole 整存取 + Layerwise 78 层 = 14 组）
1. **`acl-agg-4s`**：原生 ACL（4 Stream），每波/每层 `aclrtSynchronizeStream`。
2. **`acl-perblk-4s`**：原生 ACL（4 Stream，模拟 StoreV2），每 Block 末尾 `aclrtRecordEvent`，每波/每层逐 Block 轮询 `aclrtQueryEventStatus` + `aclrtSynchronizeEvent`（Whole=512 Event，Layer=39,936 Event）。
3. **`kernel-agg-4s`**：Ascend C Kernel（4 Stream × 32 AIV），每波/每层聚合地址表上传 + 聚合 Launch + `aclrtSynchronizeStream`（Whole=4 次，Layer=312 次）。
4. **`kernel-perblk-4s`**：Ascend C Kernel（4 Stream × `min(32, count)` AIV，不聚合 Block 模拟 StoreV2），每 Block 独立上传 32B/64B 对齐目标地址 + 1 次 Launch + `aclrtRecordEvent` + 逐 Block `Query/SyncEvent`（Whole=512 次，Layer=39,936 次）。
5. **`david-agg-4sq`**：David SDMA（A3，4 并行 Runtime SQ，batch=256），批尾/层尾 CQE（Whole=15 波/60 CQE，Layer=78 层/312 CQE，0 批间 drain）。
6. **`david-perblk-4sq`**：David SDMA（A3，4 并行 Runtime SQ，不聚合 Block 模拟 StoreV2），每 Block 独立 1 次 `halSqTaskSend`（Whole=512 次，Layer=39,936 次）+ 每 Block 尾条置 `wrCqe=1` + 非阻塞 `halCqReportRecv(timeout=0)` 逐 Block 校验 `taskId`（无 `usleep`，多 Block 同时在途，Whole=512 CQE，Layer=39,936 CQE）。
7. **`david-agg-8sq`**：David SDMA（A3，8 并行 Runtime SQ，batch=256），批尾/层尾 CQE（Whole=8 波/64 CQE，Layer=78 层/624 CQE）。

### 统一计时口径（`timing_v4`）
- **Wall 维度**：`Wall Time = Submit Wall（纯构造+下发，彻底排除显式同步与内部 drain） + Wait Wall（全部显式同步/轮询/内部 drain 等待）`
- **CPU 维度**：`Total CPU = Submit CPU + Wait CPU`，`平均核数 = 总 CPU / 总 Wall`
- **带宽聚合**：3 次重复共 60 轮的 `总有效字节 / 总墙钟时间`（严格一致，不再混用算术平均与调和平均）。

## 交付要求

- 原样回传 `REPORT.md`、`status.csv`、`means.csv`、`summary.csv`、`rounds.csv`、`environment.log` 及全部 `*.log`。
- 重点在汇总中回传 `REPORT.md` 里的**整存取（7 组）**与**Layerwise（7 组）**两张完整对照表，以及若有任意组失败/跳过时的原始错误日志。
- 退出码 2 表示有失败或跳过，仍交付已完成结果；禁止修改实验逻辑或回退接口。
