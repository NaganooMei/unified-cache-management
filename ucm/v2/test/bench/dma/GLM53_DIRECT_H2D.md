# GLM-5.3 整存取 · A5 逐 Tensor 直读 Host

沿用苏州 22 的 device 0、NUMA 3，在 950DT 开发容器中先 source 本机 CANN 的 `set_env.sh`，确认有 `bisheng` 和 `numactl`。Python 仅负责调编译器、拉起独立进程和汇总 CSV。测试进程为原生 C++，无需安装 UCM、PyTorch 或 Triton。

```bash
python3 -u ucm/v2/test/bench/dma/run_glm53_direct_h2d.py --device 0 --numa-node 3
```

| 方案 | 每轮 KV 数据搬运 | 每轮地址表上传 |
|---|---|---|
| A · native | 61,440 次 aclrtMemcpyAsync H2D | 无 |
| B · ascendc-direct | 4 次 Ascend C Kernel 直读映射的 Host，逐 Tensor 写入最终 HBM | 4 次 aclrtMemcpyAsync，共 480 KiB |

两组共用原内存对照测试的布局和校验。每次独立重复内复用同一块 mmap + aclrtHostRegisterV2(MAPPED) 内存、同一块 HBM、同一组 4 条流。注册、取设备映射地址及 B 的静态源地址和长度表上传均在初始化时完成。两组使用同一随机种子序列，Host block 顺序固定打散，每轮变更目标 block ID。每轮从构建目标地址开始计时，包含 B 的目标表上传，最后同步 4 条流。

- 每轮 512 blocks × 78 层。每 block 按字节排列为 `[16384,512,83968] × 2 + [16384,512,83968,83968,83968,83968] × 19`，共 120 个有效 Tensor。Host 步长 6,905,856 B，尾部 1,536 B 跳过。HBM 按 [tensor][block] 离散放置。
- 每条流处理 128 blocks。B 每流只启动一次 Kernel，32 个逻辑执行块各处理 480 个 Tensor。每个 Tensor 按最多 32 KiB 分段，经片上 UB 写入目标，无 HBM 中转。此配置用于验证可行性，未调优核数或分段大小。
- 先检查 AIV 映射能力并以 4 blocks 做冒烟测试。正式跑 3 个独立进程，顺序 A/B、B/A、A/B。每组预热 5 轮，正式 20 轮，预热前和正式末轮后全量回读校验。失败直接退出，无自动回退。
- 固定 NUMA 和提交 CPU，可用 `--cpu` 指定核。检查日志的 `numa_maps` 实际页分布，缺少 N 字段时记为未知。

当前目录的 `glm53-direct-*` 包含编译及各次日志、rounds.csv（120 行）、summary.csv（6 行）、means.csv（2 行）。每次重复按 3,535,011,840 B 除以轮均墙钟时间计算 GB/s，时间为 20 轮 P50，最终对 3 次重复取均值。CPU 为提交线程整轮 CPU 时间，wait 为最后 4 次 StreamSync 墙钟时间。B 同时改变了下发次数与搬运路径，带宽比表示端到端方案差异。
