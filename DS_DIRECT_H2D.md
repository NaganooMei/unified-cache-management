# DS 执行任务 · 苏州 22 · GLM-5.3 整存取 H2D

请在苏州 22 的 A5 开发容器里实际运行下面的两组测试，使用 device 0、NUMA 3。不要操作现有服务，避开 AISBench 和其他性能测试的运行窗口。

## 执行

先 source 容器里当前 CANN 的 `set_env.sh`，确认 `bisheng`、`numactl`、`python3` 可用。无需安装 UCM、PyTorch 或 Triton。用独立目录运行，保留已有工作区。

```bash
set -e
work=$(mktemp -d /work/ucm-direct-h2d.XXXXXXXX)
git clone -b feat/a5-dma-batch https://github.com/NaganooMei/unified-cache-management.git "$work"
cd "$work"
git checkout --detach 9f0df2fa13d7f80f3d997c764863662700ad76a7
git rev-parse HEAD
python3 -u ucm/v2/test/bench/dma/run_glm53_direct_h2d.py --device 0 --numa-node 3
```

## 测试口径

- A 组 `native` 逐 Tensor 调用 `aclrtMemcpyAsync`，每轮 61,440 次 H2D。
- B 组 `ascendc-direct` 每流启动一次 Ascend C Kernel，直读映射的 Host 数据并写入最终 HBM。每轮 4 次 Kernel，另计入 4 次目标地址表上传，共 480 KiB。
- 两组均为 512 blocks、78 层、120 个有效 Tensor/block、4 条流、`mmap + MAPPED`、整轮末尾同步。脚本自动做 4 blocks 冒烟测试，再跑 3 次独立重复，每组预热 5 轮、正式 20 轮。详见[实验说明](ucm/v2/test/bench/dma/GLM53_DIRECT_H2D.md)。

只允许修复编译兼容性问题，保存补丁并说明改动。不要改变拷贝路径、注册参数、负载、计时或校验逻辑。若映射、执行或校验失败，请保留原始错误码和日志，报告失败阶段，禁止回退到其他实现。

## 回报

用 Markdown 简表返回两组 GB/s、端到端 P50、提交 P50、等待 P50、线程 CPU P50（ms）及 B/A 带宽比。附上每次重复的带宽、校验结果、机器和容器、NPU、CANN、驱动、实际 commit、AIV 映射能力、绑定 CPU 和 `numa_maps` 实际页分布。页分布查不到时写未知。

保留 `glm53-direct-*` 目录并返回完整路径。成功时核对 `rounds.csv`、`summary.csv`、`means.csv` 分别有 120、6、2 行数据。
