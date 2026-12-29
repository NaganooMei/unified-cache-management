# A5 GLM-5.3 Layerwise 聚合 H2D + Triton 拆分粒度对照测试

独立实验入口，专门研究 **GLM-5.3 Layerwise（78 层逐层加载）** 下，对 21 个 Full 层采用「单块聚合 `98.5 KB` H2D + Triton Scatter 拆 3 Tensor」（其余 57 个 Shared 层直接 `82 KB` H2D）时，不同 **Triton 下发粒度（1 / 32 / 128 / 256 / 512 blk/次）** 的真实带宽、提交耗时与端到端时延。

## 一键运行（苏州 22，Device 0 空闲，固定亲和 NUMA 3）

```bash
source <CANN路径>/set_env.sh
python3 -u ucm/v2/test/bench/dma/run_glm53_layerwise_triton_compare.py --device 0 --numa-node 3
```

## 实验矩阵（7 方案 × 2 内存形态 `mallochost` / `registerv2` = 14 组）

全部负载 512 blocks × 78 层（有效数据 `3,535,011,840 B`），78 层逐层 `aclrtSynchronizeStream`，Warmup 5 / 正式 20 / 独立重复 3 次，全量逐字节校验。

| 编号 | 方案 | Streams | H2D 次数 | Triton Kernel 次数 | Staging HBM |
|---:|---|---:|---:|---:|---:|
| 1 | Layerwise 原生逐 Tensor H2D *(基线)* | 4 | 61,440 | 0 | 0 |
| 2 | Layerwise 纯单块 H2D *(理论上限)* | 4 | 39,936 | 0 | 0 |
| 3 | Layerwise 聚合 H2D + Triton (**1 blk/次**) | 4 | 39,936 | 10,752 (`grid=3`) | 0.4 MB |
| 4 | Layerwise 聚合 H2D + Triton (**32 blk/次**) | 4 | 39,936 | 336 (`grid=96`) | 12.6 MB |
| 5 | Layerwise 聚合 H2D + Triton (**128 blk/次**) | 4 | 39,936 | 84 (`grid=384`) | 50.4 MB |
| 6 | Layerwise 聚合 H2D + Triton (**256 blk/次**) | 2 | 39,936 | 42 (`grid=768`) | 50.4 MB |
| 7 | Layerwise 聚合 H2D + Triton (**512 blk/次**) | 1 | 39,936 | 21 (`grid=1536`) | 50.4 MB |

## 输出产物

在当前目录生成 `glm53-layer-triton-*`：
- `REPORT.md`：核心对照表（含相对基线提速、端到端 Wall 与提交 Submit）、逐 Repeat（r1/r2/r3）稳定性明细、全量明细及 `/proc/<pid>/numa_maps` 核验。
- `means.csv` / `summary.csv` / `s<id>-<scheme>-<mem>-r<rep>.csv|.log` / `environment.log`。
