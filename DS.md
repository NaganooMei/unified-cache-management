# DS 执行任务 · 苏州 22 · GLM-5.3 A5 H2D 第一批单测

请在苏州 22 的 `lzx-a5-staging-22` 容器，使用 device 0、NUMA 3、CPU 288 实际运行全部 51 组。不要操作现有推理服务，不要与 AISBench 或其他性能测试同时跑。无需安装 UCM、Mooncake、PyTorch 或 Triton。无需调整系统大页、驱动或容器权限。

## 执行步骤

如未拉取仓库，先用新目录，保留其他工作区。若已经按提示词拉取并切到指定 commit，直接在该目录执行第二段。

```bash
work=$(mktemp -d /work/ucm-sweep.XXXXXXXX)
git clone --single-branch -b feat/a5-dma-batch https://github.com/NaganooMei/unified-cache-management.git "$work"
cd "$work"
```

先 source 容器里实际安装的 CANN 9.3.0.P257 的 set_env.sh，确认 g++、bisheng、numactl、python3 可用。检查 CPU 288 仍属于 node 3。保留实际 commit 和日志。

```bash
git rev-parse HEAD
python3 -u ucm/v2/test/bench/dma/run_glm53_sweep.py --device 0 --numa-node 3 --cpu 288
echo "SWEEP_RC=$?"
```

默认自动编译、冒烟、正式跑。512 blocks、78 层真实 IO，预热 5 轮，正式 20 轮，独立重复 3 次。某组失败时脚本会继续其余组。返回 2 表示有组失败，请照常整理已成功的结果。大页/VMM/HAL 不支持时保留错误，不用其他内存或 ACL 路径替代。只允许修复编译兼容问题，另存补丁并说明。详见[测试方法](ucm/v2/test/bench/dma/GLM53_SWEEP.md)。

## 回报

请用简短 Markdown 表格给出带宽、端到端 P50/P95、提交、等待、CPU P50 和三次重复的带宽。优先回答以下问题。

1. 同样注册参数下，memfd 换显式大页提升多少？按实际 smaps 和 NUMA 页分布标注。packed 与最终离散拷贝分开比较。
2. 整存取和逐层分别哪个 streams × blockDim 最快？达到峰值 95% 的最小组合是什么？
3. 排序、分片、双缓冲各自有多少净收益？
4. HAL 是否实际提交并通过校验？对比相同内存下的 native，列出 wqe_convert、sq_send、queues、poll。无法运行时列明失败阶段、原始错误码和缺失符号。

附上环境、退出码和通过组数。保留整个 glm53-sweep-* 目录，返回完整路径，包括 REPORT.md、全部 CSV、编译和运行日志。上次双基线的说明保留在 [DS_DIRECT_H2D.md](DS_DIRECT_H2D.md)，本次无需额外运行。
