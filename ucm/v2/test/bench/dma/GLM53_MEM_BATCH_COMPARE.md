# A5 GLM-5.3 整存取 H2D：Host 内存形态与 Batch 粒度对照测试

独立于既有标准测试，专门控制变量研究两个问题：
1. **Host 内存申请/注册方式**：`aclrtMallocHost` vs `mmap + aclrtHostRegisterV2(PINNED)` vs `mmap + aclrtHostRegisterV2(PINNED | MAPPED)`。
2. **BatchV2 聚合粒度**：四流下 `1 Block/批` vs `128 Block/批`；单流下 `1 Block/批` vs `512 Block/批`。

## 一键运行（深圳 87，Device 0，固定 NUMA 3）

```bash
source /usr/local/Ascend/cann-9.3.0.P257/set_env.sh
python3 -u ucm/v2/test/bench/dma/run_glm53_mem_batch_compare.py --device 0 --numa-node 3
```

- 脚本自动在 NUMA 3（CPU 288–383）内挑选同一颗最空闲的物理核作为提交线程核，并全程通过 `numactl --membind=3 --physcpubind=<cpu>`（及子进程亲和性设置）锁定 CPU 与内存分配。
- 如需手动指定提交核，可附加 `--cpu <core_id>`；如仅需先对比前两种内存形态，可附加 `--mem-modes mallochost registerv2`。

## 实验矩阵（7 种方案 × 3 种内存形态 = 21 组）

全部采用整存取 512 blocks（120 有效 IO/block，有效数据 3,535,011,840 B，Host 步长 6,905,856 B，固定随机 Host/Device 块打散），全部使用 `aclrtSynchronizeStream`，无逐 Block Event，无高频逐 API 打点。

| 编号 | 方案 | Streams | 每轮调用 |
|---:|---|---:|---|
| 1 | 原生逐 Tensor H2D | 4 | 61,440 次 `aclrtMemcpyAsync` |
| 2 | 纯大块 H2D | 4 | 512 次 `aclrtMemcpyAsync`（目标为独立连续 HBM Buffer） |
| 3 | IO 聚合 + Triton Scatter | 4 | 512 次大块 H2D + 512 次 Kernel（含 4 次动态目标地址表上传） |
| 4 | Batch 每 1 Block 一批 | 4 | 512 批 × 120 IO（`aclrtMemcpyBatchAsyncV2`） |
| 5 | Batch 每 128 Block 一批 | 4 | 4 批 × 15,360 IO（`aclrtMemcpyBatchAsyncV2`） |
| 6 | Batch 每 1 Block 一批 | 1 | 512 批 × 120 IO（`aclrtMemcpyBatchAsyncV2`） |
| 7 | Batch 全部 512 Block 一批 | 1 | 1 批 × 61,440 IO（`aclrtMemcpyBatchAsyncV2`） |

## 输出产物

运行完成后在当前目录生成 `glm53-mem-batch-*`：
- `REPORT.md`：汇总对照表（同一方案不同内存形态、单流 1 vs 512 Block、四流 1 vs 128 Block、`/proc/<pid>/numa_maps` 核验）。
- `means.csv`：3 次独立重复均值。
- `summary.csv`：每次成功重复的汇总。
- `s<id>-<scheme>-<mem>-r<rep>.csv` / `.log`：逐轮原始数据与单次运行日志。
- `environment.log`：CPU 拓扑、NUMA 拓扑、容器亲和性与主数据区物理页分布记录。
