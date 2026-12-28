"""GLM-5.3 A5 baseline and event ablations. Source CANN, then run --device 0."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback

from run_glm53_scatter import HERE, SIZES, Launch, Prepare, build, save

CASES = {
    1: "whole-native",
    2: "whole-batch-1",
    3: "whole-batch-4",
    4: "whole-bounce",
    5: "whole-triton",
    6: "layer-native",
    7: "layer-batch-1",
    8: "layer-batch-4",
    9: "whole-native-event",
    10: "layer-native-event",
}
TIMES = (
    "wall submit wait cpu build_cpu h2d_cpu d2d_cpu kernel_cpu dst_build_cpu "
    "dst_upload_cpu dst_upload_wall record_cpu query_cpu event_sync_cpu "
    "stream_sync_cpu full_submit shared_submit"
).split()
COUNTS = (
    "bytes ios h2d_calls d2d_calls kernel_calls dst_upload_calls record_calls "
    "query_calls not_ready event_sync_calls stream_sync_calls ghosts"
).split()


class Sample(ct.Structure):
    _fields_ = [(k + "_ms", ct.c_double) for k in TIMES] + [
        (k, ct.c_uint64) for k in COUNTS
    ]


def expected(case, blocks):
    layer = case in (6, 7, 8, 10)
    phases = 78 if layer else 1
    streams = 1 if case in (2, 7) else 4
    events = blocks * phases if case in (9, 10) else 0
    calls = 120 * blocks
    if case in (2, 3, 7, 8):
        calls = phases * streams
    elif case in (4, 5):
        calls = blocks
    return streams, dict(
        bytes=6904320 * blocks,
        ios=120 * blocks,
        h2d_calls=calls,
        d2d_calls=120 * blocks if case == 4 else 0,
        kernel_calls=blocks if case == 5 else 0,
        dst_upload_calls=4 if case == 5 else 0,
        record_calls=events,
        event_sync_calls=events,
        stream_sync_calls=0 if events else phases * streams,
        ghosts=114 * blocks if layer else 0,
    )


def triton_callbacks(device, blocks):
    import torch
    from glm53_scatter_triton import Scatter, scatter_block

    class DynamicScatter(Scatter):
        def prepare(self, sources, destination):
            try:
                # One fixed staging buffer per lane. C++ uploads fresh destination
                # addresses on each lane's own stream before that lane's kernels.
                tables = torch.tensor(
                    sources[: 4 * self.count], dtype=torch.int64, device=self.device
                ).view(4, self.count)
                self.src = tables.unbind() * self.blocks_per_lane
                self.dst_table = torch.empty(
                    (4, self.blocks_per_lane, self.count),
                    device=self.device,
                    dtype=torch.int64,
                )
                self.dst = tuple(
                    self.dst_table[b % 4, b // 4] for b in range(self.blocks)
                )
                destination[0] = self.dst_table.data_ptr()
                self.kernel = scatter_block[(self.count,)]
                torch.npu.synchronize()
                return 0
            except BaseException:
                traceback.print_exc()
                return 1

    op = DynamicScatter(device, blocks, SIZES)
    op.blocks_per_lane = blocks // 4
    return (ct.c_void_p * 4)(*op.handles), Prepare(op.prepare), Launch(op.launch)


def run_child(args):
    case = args.case
    callbacks = (None, Prepare(), Launch())
    if case == 5:
        callbacks = triton_callbacks(args.device, args.blocks)
    run = ct.CDLL(str(args.lib)).RunStandard
    run.argtypes = [ct.c_int] * 6 + [
        ct.POINTER(ct.c_void_p),
        Prepare,
        Launch,
        ct.POINTER(Sample),
    ]
    run.restype = ct.c_int
    samples = (Sample * (2 * args.rounds))()
    rc = run(
        args.device,
        case,
        args.blocks,
        args.warmup,
        args.rounds,
        args.repeat,
        *callbacks,
        samples,
    )
    if rc:
        raise RuntimeError(f"{CASES[case]} failed rc={rc}")
    streams, counts = expected(case, args.blocks)
    rows = []
    for i, sample in enumerate(samples):
        profile = int(i >= args.rounds)
        row = dict(
            id=case,
            case=CASES[case],
            repeat=args.repeat,
            round=i % args.rounds + 1,
            profile=profile,
            blocks=args.blocks,
            streams=streams,
        )
        for key, _ in Sample._fields_:
            row[key] = getattr(sample, key)
        for k, v in counts.items():
            if row[k] != v:
                raise ValueError(f"sample {i} {k}={row[k]}, expected {v}")
        if row["query_calls"] != row["record_calls"] + row["not_ready"]:
            raise ValueError("FIFO query count mismatch")
        if not (
            0 < row["submit_ms"] <= row["wall_ms"]
            and 0 <= row["wait_ms"] <= row["wall_ms"]
        ):
            raise ValueError("invalid round timing")
        if not profile:
            for k in TIMES[4:-2]:
                row[k + "_ms"] = None
        rows.append(row)
    print("verification passed")
    print("samples=" + json.dumps(rows))


def summarize(rows):
    base = [r for r in rows if not r["profile"]]
    prof = [r for r in rows if r["profile"]]
    r = base[0]
    result = {
        k: r[k]
        for k in ("id", "case", "repeat", "blocks", "streams", *COUNTS)
        if k not in ("not_ready", "query_calls")
    }
    result["GBps"] = r["bytes"] / 1e6 / statistics.mean(s["wall_ms"] for s in base)
    for key in ("wall", "submit", "wait", "cpu", "full_submit", "shared_submit"):
        result[key + "_p50_ms"] = statistics.median(s[key + "_ms"] for s in base)
    for key in TIMES:
        result["prof_" + key + "_p50_ms"] = statistics.median(
            s[key + "_ms"] for s in prof
        )
    for key in ("query_calls", "not_ready"):
        result[key + "_avg"] = statistics.mean(s[key] for s in base)
        result["prof_" + key + "_avg"] = statistics.mean(s[key] for s in prof)
    result["profile_delta_pct"] = 100 * (
        result["prof_wall_p50_ms"] / result["wall_p50_ms"] - 1
    )
    return result


def write_report(out, means, failed, args):
    lines = [
        "# GLM-5.3 单卡 H2D 基准",
        "",
        f"Device {args.device}，{args.blocks} blocks，{args.blocks*120:,} 个有效 IO，"
        f"每轮 {args.blocks*6904320:,} B。每组独立重复 {args.repeats} 次，"
        f"基准和打点各预热 {args.warmup} 轮、测量 {args.rounds} 轮。",
        "",
        "Host 使用 mmap 和 aclrtHostRegisterV2(PINNED)。整存取每块 120 个 IO，"
        "逐层遍历 21 个独立 Indexer 层和 57 个共享层。每轮重新生成目标地址。",
        "",
        "每行取各次独立重复的均值。带宽按未打点的有效字节数与总墙钟时间计算，"
        "下表时间为未打点的每轮 P50，单位 ms。逐层模式共 78 次层间同步。"
        "仅列出全部重复均通过数据校验的组。",
        "",
        "| 组 | 方案 | 流 | GB/s | 总耗时 | 提交 | 等待 | 线程 CPU |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in means.values():
        lines.append(
            "| {id} | {case} | {streams} | {GBps:.2f} | {wall_p50_ms:.3f} | "
            "{submit_p50_ms:.3f} | {wait_p50_ms:.3f} | {cpu_p50_ms:.3f} |".format(**r)
        )
    lines.extend(
        [
            "",
            "## 同步方式对照",
            "",
            "以 StreamSync 为基线。差值为逐 block Record + FIFO Query + EventSync 减去基线，"
            "仅模拟完成事件处理，不包含完整 Reactor。Query 和未就绪为未打点每轮平均次数。",
            "",
            "| 组 | 总耗时差 ms | CPU 差 ms | 带宽变化 | Query | 未就绪 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a, b in [(1, 9), (6, 10)]:
        if a not in means or b not in means:
            continue
        x, y = means[a], means[b]
        lines.append(
            f"| {b} vs {a} | {y['wall_p50_ms']-x['wall_p50_ms']:+.3f} | "
            f"{y['cpu_p50_ms']-x['cpu_p50_ms']:+.3f} | "
            f"{100*(y['GBps']/x['GBps']-1):+.2f}% | "
            f"{y['query_calls_avg']:.1f} | {y['not_ready_avg']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 打点分项",
            "",
            "单位为提交线程每轮 CPU P50（ms）。打点扰动为打点后相对未打点的墙钟 P50 变化。"
            "第 5 组地址表构造与上传均在计时内。",
            "",
            "| 组 | H2D | D2D | Kernel | 地址表构造 | 地址表上传 | Record | Query | EventSync | StreamSync | 扰动 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in means.values():
        keys = "h2d d2d kernel dst_build dst_upload record query event_sync stream_sync".split()
        values = " | ".join(f"{r['prof_'+k+'_cpu_p50_ms']:.3f}" for k in keys)
        lines.append(f"| {r['id']} | {values} | {r['profile_delta_pct']:+.2f}% |")
    layer_rows = [r for r in means.values() if r["id"] in (6, 7, 8, 10)]
    if layer_rows:
        lines.extend(
            [
                "",
                "## 逐层提交时间",
                "",
                "单位 ms/层。以每轮同类层的提交总时长除以层数，再取 P50。包含地址构造，不含等待。",
                "",
                "| 组 | 独立 Indexer 层 | 共享层 |",
                "|---|---:|---:|",
            ]
        )
        for r in layer_rows:
            lines.append(
                f"| {r['id']} | {r['full_submit_p50_ms']/21:.4f} | "
                f"{r['shared_submit_p50_ms']/57:.4f} |"
            )
    if failed:
        lines.extend(["", "## 未完成的运行", "", *[f"- {v}" for v in failed]])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--blocks", type=int, default=512, help="Use 512 for standard runs")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cases", type=int, nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--case", type=int, choices=CASES, help=argparse.SUPPRESS)
    p.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    p.add_argument("--lib", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if (
        args.device < 0
        or args.warmup < 0
        or min(args.rounds, args.repeats) < 1
        or not 4 <= args.blocks <= 512
        or args.blocks % 4
        or len(set(args.cases)) != len(args.cases)
    ):
        p.error(
            "Use unique cases, 4-512 blocks divisible by 4, nonnegative device/warmup and positive rounds/repeats"
        )
    if args.case:
        return run_child(args)
    out = Path(tempfile.mkdtemp(prefix="glm53-standard-", dir=Path.cwd())).resolve()
    print("Results:", out, flush=True)
    with (out / "environment.log").open("w") as f:
        print(sys.version, vars(args), file=f, flush=True)
        for cmd in (["git", "-C", str(HERE), "rev-parse", "HEAD"], ["npu-smi", "info"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    lib, cann = build(out, "glm53_standard")
    env = dict(os.environ, TASK_QUEUE_ENABLE="0", PYTHONDONTWRITEBYTECODE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(cann / "lib64"), env.get("LD_LIBRARY_PATH")])
    )
    rows, failed = [], []
    for repeat in range(1, args.repeats + 1):
        # Pair the native controls with the event ablations; reverse order on even repeats.
        order = [c for c in (1, 9, 2, 3, 4, 5, 6, 10, 7, 8) if c in args.cases]
        for case in order if repeat % 2 else reversed(order):
            label = f"{case:02d}-{CASES[case]}-r{repeat}"
            print(label, flush=True)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--lib",
                str(lib),
                "--case",
                str(case),
                "--repeat",
                str(repeat),
                "--device",
                str(args.device),
                "--blocks",
                str(args.blocks),
                "--rounds",
                str(args.rounds),
                "--warmup",
                str(args.warmup),
            ]
            path = out / (label + ".log")
            with path.open("w") as log:
                rc = subprocess.run(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            text = path.read_text(errors="replace")
            payload = [
                line[8:] for line in text.splitlines() if line.startswith("samples=")
            ]
            if rc or len(payload) != 1 or "verification passed" not in text:
                failed.append(f"{label}.log (exit {rc})")
                print("FAILED", failed[-1], text[-1200:], flush=True)
                continue
            samples = json.loads(payload[0])
            save(out / (label + ".csv"), samples)
            row = summarize(samples)
            rows.append(row)
            save(out / "summary.csv", rows)
            print(
                f"verified {row['GBps']:.2f} GB/s P50 {row['wall_p50_ms']:.3f} ms",
                flush=True,
            )
    means = {}
    for case in sorted(args.cases):
        group = [r for r in rows if r["id"] == case]
        if len(group) != args.repeats:
            continue
        means[case] = {
            k: (v if k == "case" else statistics.mean(r[k] for r in group))
            for k, v in group[0].items()
            if k != "repeat"
        }
    if means:
        save(out / "means.csv", list(means.values()))
    write_report(out, means, failed, args)
    print("Results:", out)
    if failed:
        raise SystemExit("Incomplete experiments: " + ", ".join(failed))


if __name__ == "__main__":
    main()
