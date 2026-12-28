# A5 GLM-5.3 二期对照测试：整存取 H2D+Scatter 复测 与 Layerwise 逐层加载

独立测试入口，不修改既有基准脚本，专门验证两组问题：
1. **Part A（整存取 H2D + Scatter）**：在空卡 + NUMA 3 绑定下复测 Triton Scatter 稳定性，同时对比「纯大块 H2D」「`aclrtMemcpyAsync` D2D Scatter」「逐 Block Triton Scatter」「每 16 Block 分块 Triton Scatter」。
2. **Part B（Layerwise 逐层加载，无 Triton）**：78 层逐层同步，对比原生逐 Tensor、纯单块 H2D 上限、BatchV2 4 流（128 blk/批）与 BatchV2 1 流（512 blk/批）在 `MallocHost` vs `RegisterV2(PINNED)` 下的表现。

## 一键运行（深圳 87，确保 Device 0 空闲，固定 NUMA 3）

```bash
source /usr/local/Ascend/cann-9.3.0.P257/set_env.sh
python3 -u ucm/v2/test/bench/dma/run_glm53_scatter_layer_compare.py --device 0 --numa-node 3
```

## 实验矩阵（默认 20 组 = Part A 12 组 + Part B 8 组）

全部负载 512 blocks × 120 有效 IO = 61,440 IO（每轮有效数据 `3,535,011,840 B`），全部使用 `aclrtSynchronizeStream`，Warmup 5 / 正式 20 / 独立重复 3 次，全量逐字节校验。

### Part A：整存取 H2D + Scatter（默认 `mallochost` / `registerv2` / `registerv2_mapped`）

| 编号 | 方案 | Streams | 每轮调用 |
|---:|---|---:|---|
| 1 | 整存取纯大块 H2D（上限锚点） | 4 | 512 次 `6.90 MB` H2D（连续 HBM） |
| 2 | 整存取 H2D + MemcpyAsync D2D | 4 | 512 次 `6.90 MB` H2D + 61,440 次 D2D |
| 3 | 整存取 H2D + 逐 Block Triton | 4 | 512 次 `6.90 MB` H2D + 512 次 Triton Kernel |
| 4 | 整存取 H2D + 分块 Triton (16blk/批) | 4 | 512 次 `6.90 MB` H2D + 32 次 Triton Kernel |

### Part B：Layerwise 逐层正常拷贝（默认 `mallochost` / `registerv2`，78 层逐层同步）

| 编号 | 方案 | Streams | 78 层总调用 |
|---:|---|---:|---|
| 5 | Layerwise 原生逐 Tensor H2D | 4 | 61,440 次 `aclrtMemcpyAsync` + 312 次 Sync |
| 6 | Layerwise 纯单块 H2D（上限锚点） | 4 | 39,936 次 `82/98.5 KB` H2D + 312 次 Sync |
| 7 | Layerwise Batch 按层 4 流 (128blk/批) | 4 | 312 批 `BatchV2`（128/384 IO）+ 312 次 Sync |
| 8 | Layerwise Batch 按层 1 流 (512blk/批) | 1 | 78 批 `BatchV2`（512/1536 IO）+ 78 次 Sync |

## 输出产物

在当前目录生成 `glm53-scatter-layer-*`：
- `REPORT.md`：Part A / Part B 核心对照表、**逐 Repeat（r1/r2/r3）稳定性明细表**、整存取 vs Layerwise 纯单块上限对比、全量配置明细与 `/proc/<pid>/numa_maps` 核验。
- `means.csv` / `summary.csv` / `s<id>-<scheme>-<mem>-r<rep>.csv|.log` / `environment.log`。
