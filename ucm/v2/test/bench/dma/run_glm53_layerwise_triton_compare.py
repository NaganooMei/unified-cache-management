"""GLM-5.3 Layerwise H2D + Triton Scatter granularity benchmark.

Compares baseline, pure single-block H2D ceiling, and 1/32/128/256/512-block
Triton Scatter granularities across 78 layers (57 shared direct + 21 full scatter).

Source CANN set_env.sh, ensure target Device is idle, then run:
  python3 -u ucm/v2/test/bench/dma/run_glm53_layerwise_triton_compare.py --device 0 --numa-node 3
"""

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
import time
import traceback

from run_glm53_mem_batch_compare import (
    MEM_MODES,
    MEM_ORDER,
    parse_numa_summary,
    pct_delta,
    pin_current_process,
    select_idle_physical_cpu,
)
from run_glm53_scatter import HERE, Launch, Prepare, build, save
from run_glm53_scatter_layer_compare import snapshot_npu_smi

PAYLOAD_PER_BLOCK = 6904320
IOS_PER_BLOCK = 120
LAYERS = 78
FULL_LAYERS = 21
FULL_LAYER_SIZES = [83968, 16384, 512]

# (slug, label_template, lanes, chunk_mode)
# chunk_mode: None (non-triton), "1", "quarter_lane", "full_lane"
SCHEMES = {
    1: ("layer-native-4s", "Layerwise 原生逐 Tensor H2D (4s 基线)", 4, None),
    2: ("layer-packed-4s", "Layerwise 纯单块 H2D (4s 理论上限)", 4, None),
    3: ("layer-triton-1blk-4s", "Layerwise 聚合 H2D + Triton ({chunk}blk/次, 4s)", 4, "1"),
    4: ("layer-triton-32blk-4s", "Layerwise 聚合 H2D + Triton ({chunk}blk/次, 4s)", 4, "quarter_lane"),
    5: ("layer-triton-128blk-4s", "Layerwise 聚合 H2D + Triton ({chunk}blk/次, 4s)", 4, "full_lane"),
    6: ("layer-triton-256blk-2s", "Layerwise 聚合 H2D + Triton ({chunk}blk/次, 2s)", 2, "full_lane"),
    7: ("layer-triton-512blk-1s", "Layerwise 聚合 H2D + Triton ({chunk}blk/次, 1s)", 1, "full_lane"),
}


class Sample(ct.Structure):
    _fields_ = [
        ("wall_ms", ct.c_double),
        ("submit_ms", ct.c_double),
        ("wait_ms", ct.c_double),
        ("cpu_ms", ct.c_double),
        ("bytes", ct.c_uint64),
        ("ios", ct.c_uint64),
        ("h2d_calls", ct.c_uint64),
        ("kernel_calls", ct.c_uint64),
        ("dst_upload_calls", ct.c_uint64),
        ("stream_sync_calls", ct.c_uint64),
        ("submit_cpu", ct.c_int32),
        ("reserved", ct.c_int32),
    ]


def resolve_chunk(scheme_id, blocks):
    _, _, lanes, mode = SCHEMES[scheme_id]
    per_lane = blocks // lanes
    if mode is None or mode == "1":
        return 1
    if mode == "quarter_lane":
        return max(1, per_lane // 4)
    if mode == "full_lane":
        return per_lane
    raise ValueError(f"Unknown chunk mode {mode}")


def scheme_label(scheme_id, blocks):
    _, tmpl, _, _ = SCHEMES[scheme_id]
    return tmpl.format(chunk=resolve_chunk(scheme_id, blocks))


def expected_counts(scheme_id, blocks):
    _, _, lanes, mode = SCHEMES[scheme_id]
    chunk = resolve_chunk(scheme_id, blocks)
    if scheme_id == 1:
        h2d, kern, up = blocks * IOS_PER_BLOCK, 0, 0
    elif scheme_id == 2:
        h2d, kern, up = LAYERS * blocks, 0, 0
    else:
        h2d = LAYERS * blocks
        kern = FULL_LAYERS * (blocks // chunk)
        up = FULL_LAYERS * lanes
    return dict(
        bytes=PAYLOAD_PER_BLOCK * blocks,
        ios=IOS_PER_BLOCK * blocks,
        h2d_calls=h2d,
        kernel_calls=kern,
        dst_upload_calls=up,
        stream_sync_calls=LAYERS * lanes,
    )


def layer_triton_callbacks(device, blocks, lanes, chunk_blocks):
    import torch
    import torch_npu  # noqa: F401
    from glm53_scatter_triton import scatter_block

    per_lane = blocks // lanes
    num_chunks = per_lane // chunk_blocks
    chunk_io = chunk_blocks * 3

    class LayerScatter:
        def __init__(self):
            self.device = f"npu:{device}"
            torch.npu.set_device(device)
            self.streams = [torch.npu.Stream() for _ in range(lanes)]
            self.handles = [int(s.npu_stream) for s in self.streams]
            if len(set(self.handles)) != lanes or not all(self.handles):
                raise RuntimeError(f"Expected {lanes} distinct NPU streams")
            self.sizes = torch.tensor(
                FULL_LAYER_SIZES * chunk_blocks, device=self.device, dtype=torch.int32
            )
            self.src = None
            self.dst_table = None
            self.dst = None
            self.kernel = None

        def prepare(self, sources, destination):
            try:
                tables = torch.tensor(
                    sources[: lanes * chunk_io], dtype=torch.int64, device=self.device
                ).view(lanes, chunk_io)
                self.src = tables.unbind()
                self.dst_table = torch.empty(
                    (FULL_LAYERS, lanes, num_chunks, chunk_io),
                    device=self.device,
                    dtype=torch.int64,
                )
                self.dst = tuple(
                    self.dst_table[fi, lane, c]
                    for fi in range(FULL_LAYERS)
                    for lane in range(lanes)
                    for c in range(num_chunks)
                )
                self.kernel = scatter_block[(chunk_io,)]
                destination[0] = self.dst_table.data_ptr()
                torch.npu.synchronize()
                return 0
            except BaseException:
                traceback.print_exc()
                return 1

        def launch(self, launch_idx):
            try:
                lane = (launch_idx // num_chunks) % lanes
                with torch.npu.stream(self.streams[lane]):
                    self.kernel(
                        self.src[lane], self.dst[launch_idx], self.sizes, TILE=8192
                    )
                return 0
            except BaseException:
                traceback.print_exc()
                return 1

    scatter = LayerScatter()
    streams = (ct.c_void_p * lanes)(*scatter.handles)
    prep_cb = Prepare(scatter.prepare)
    launch_cb = Launch(scatter.launch)
    streams._keepalive = (scatter, prep_cb, launch_cb)
    return streams, prep_cb, launch_cb


def run_child(args):
    pin_current_process(args.cpu)
    scheme_id = args.scheme
    mem_key = args.mem_mode
    mem_id, _ = MEM_MODES[mem_key]
    slug, _, lanes, mode = SCHEMES[scheme_id]
    chunk_blocks = resolve_chunk(scheme_id, args.blocks)

    callbacks = (None, Prepare(), Launch())
    if mode is not None:
        callbacks = layer_triton_callbacks(args.device, args.blocks, lanes, chunk_blocks)

    run = ct.CDLL(str(args.lib)).RunLayerTriton
    run.argtypes = [ct.c_int] * 8 + [
        ct.POINTER(ct.c_void_p),
        Prepare,
        Launch,
        ct.POINTER(Sample),
    ]
    run.restype = ct.c_int
    samples = (Sample * args.rounds)()
    rc = run(
        args.device,
        scheme_id,
        mem_id,
        args.blocks,
        chunk_blocks,
        args.warmup,
        args.rounds,
        args.repeat,
        *callbacks,
        samples,
    )
    if rc:
        raise RuntimeError(f"{slug}/{mem_key} failed rc={rc}")

    counts = expected_counts(scheme_id, args.blocks)
    rows = []
    for idx, sample in enumerate(samples):
        row = dict(
            scheme_id=scheme_id,
            scheme=slug,
            mem_mode=mem_key,
            repeat=args.repeat,
            round=idx + 1,
            blocks=args.blocks,
            chunk_blocks=chunk_blocks if mode is not None else 0,
            streams=lanes,
            wall_ms=sample.wall_ms,
            submit_ms=sample.submit_ms,
            wait_ms=sample.wait_ms,
            cpu_ms=sample.cpu_ms,
            GBps=sample.bytes / 1e6 / sample.wall_ms,
            bytes=sample.bytes,
            ios=sample.ios,
            h2d_calls=sample.h2d_calls,
            kernel_calls=sample.kernel_calls,
            dst_upload_calls=sample.dst_upload_calls,
            stream_sync_calls=sample.stream_sync_calls,
            submit_cpu=sample.submit_cpu,
            verified=1,
        )
        for k, v in counts.items():
            if row[k] != v:
                raise ValueError(f"round {idx+1} {k}={row[k]}, expected {v}")
        if not (
            row["wall_ms"] > 0
            and 0 <= row["submit_ms"] <= row["wall_ms"] + 1e-3
            and 0 <= row["wait_ms"] <= row["wall_ms"] + 1e-3
        ):
            raise ValueError(
                f"invalid timing round {idx+1}: wall={row['wall_ms']} "
                f"submit={row['submit_ms']} wait={row['wait_ms']}"
            )
        rows.append(row)
    print("verification passed")
    print("samples=" + json.dumps(rows))


def summarize_repeat(rows, numa_info):
    r0 = rows[0]
    mean_wall = statistics.mean(r["wall_ms"] for r in rows)
    return dict(
        scheme_id=r0["scheme_id"],
        scheme=r0["scheme"],
        mem_mode=r0["mem_mode"],
        repeat=r0["repeat"],
        blocks=r0["blocks"],
        chunk_blocks=r0["chunk_blocks"],
        streams=r0["streams"],
        bytes=r0["bytes"],
        ios=r0["ios"],
        h2d_calls=r0["h2d_calls"],
        kernel_calls=r0["kernel_calls"],
        dst_upload_calls=r0["dst_upload_calls"],
        stream_sync_calls=r0["stream_sync_calls"],
        GBps=r0["bytes"] / 1e6 / mean_wall,
        wall_mean_ms=mean_wall,
        wall_p50_ms=statistics.median(r["wall_ms"] for r in rows),
        submit_p50_ms=statistics.median(r["submit_ms"] for r in rows),
        wait_p50_ms=statistics.median(r["wait_ms"] for r in rows),
        cpu_p50_ms=statistics.median(r["cpu_ms"] for r in rows),
        submit_cpu=r0["submit_cpu"],
        verified=1,
        numa_maps="; ".join(numa_info["numa_maps"]),
    )


def write_report(out, summary_rows, means, failed, args, selected_cpu, numa_records):
    has_map = "registerv2_mapped" in args.mem_modes
    lines = [
        "# GLM-5.3 Layerwise 聚合 H2D + Triton 拆分粒度对照报告",
        "",
        f"- **设备**：Device {args.device}，NUMA Node {args.numa_node}，提交线程固定物理核 CPU `{selected_cpu}`",
        f"- **负载**：Layerwise 78 层（57 层 Shared 直写 82 KB + 21 层 Full 聚合 98.5 KB 后 Triton 拆 3 Tensor），"
        f"{args.blocks} blocks × {IOS_PER_BLOCK} 有效 IO = {args.blocks * IOS_PER_BLOCK:,} IO，"
        f"每轮有效数据 {args.blocks * PAYLOAD_PER_BLOCK:,} B（{args.blocks * PAYLOAD_PER_BLOCK / 1e9:.3f} GB）",
        f"- **测试口径**：78 层逐层 `aclrtSynchronizeStream`，无逐 block Event / 无高频打点；"
        f"Warmup {args.warmup} / 正式 {args.rounds} / 独立重复 {args.repeats} 次，全量逐字节校验",
        f"- **Host 内存形态**：`{', '.join(args.mem_modes)}`",
        "",
        f"## 一、核心对照表（{args.repeats} 次独立重复均值）",
        "",
    ]

    def fmt_gb(r, mk):
        if r:
            return f"{r['GBps']:.2f}"
        return "—" if mk not in args.mem_modes else "FAIL"

    def fmt_wall(r):
        return f"{r['wall_p50_ms']:.2f}" if r else "—"

    def fmt_sub(r):
        return f"{r['submit_p50_ms']:.2f}" if r else "—"

    if has_map:
        lines.extend(
            [
                "| 方案 | Kernel 次数 | MallocHost GB/s | RegisterV2 GB/s | RegV2+Mapped GB/s | 端到端 Wall (M / P / M+P) ms | 提交 Submit (M / P / M+P) ms |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for sid in sorted(args.schemes):
            cnt = expected_counts(sid, args.blocks)["kernel_calls"]
            m = means.get((sid, "mallochost"))
            p = means.get((sid, "registerv2"))
            pm = means.get((sid, "registerv2_mapped"))
            lines.append(
                f"| {sid}. {scheme_label(sid, args.blocks)} | {cnt:,} | "
                f"{fmt_gb(m, 'mallochost')} | {fmt_gb(p, 'registerv2')} | {fmt_gb(pm, 'registerv2_mapped')} | "
                f"{fmt_wall(m)} / {fmt_wall(p)} / {fmt_wall(pm)} | {fmt_sub(m)} / {fmt_sub(p)} / {fmt_sub(pm)} |"
            )
    else:
        lines.extend(
            [
                "| 方案 | Kernel 次数 | MallocHost GB/s | RegisterV2 GB/s | 相对基线 (MallocHost) | 两者端到端 Wall (ms) | 两者提交 Submit (ms) |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
        )
        base_m = means.get((1, "mallochost"))
        for sid in sorted(args.schemes):
            cnt = expected_counts(sid, args.blocks)["kernel_calls"]
            m = means.get((sid, "mallochost"))
            p = means.get((sid, "registerv2"))
            vs_base = pct_delta(m["GBps"], base_m["GBps"]) if (m and base_m) else "—"
            lines.append(
                f"| {sid}. {scheme_label(sid, args.blocks)} | {cnt:,} | "
                f"{fmt_gb(m, 'mallochost')} | {fmt_gb(p, 'registerv2')} | {vs_base} | "
                f"{fmt_wall(m)} / {fmt_wall(p)} | {fmt_sub(m)} / {fmt_sub(p)} |"
            )

    lines.extend(
        [
            "",
            "## 二、逐 Repeat 稳定性明细（r1 / r2 / r3）",
            "",
            "| 方案 | 内存形态 | r1 GB/s (Wall/Sub ms) | r2 GB/s (Wall/Sub ms) | r3 GB/s (Wall/Sub ms) | 极差比 (Max/Min) |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for sid in sorted(args.schemes):
        for mk in args.mem_modes:
            _, mlabel = MEM_MODES[mk]
            reps = {
                r["repeat"]: r
                for r in summary_rows
                if r["scheme_id"] == sid and r["mem_mode"] == mk
            }
            if not reps:
                continue
            cells, gbs = [], []
            for rep_i in range(1, 4):
                r = reps.get(rep_i)
                if r:
                    gbs.append(r["GBps"])
                    cells.append(
                        f"{r['GBps']:.2f} ({r['wall_p50_ms']:.1f}/{r['submit_p50_ms']:.1f})"
                    )
                else:
                    cells.append("—")
            ratio = f"{max(gbs) / min(gbs):.2f}x" if len(gbs) >= 2 and min(gbs) > 0 else "—"
            lines.append(
                f"| {sid}. {scheme_label(sid, args.blocks)} | {mlabel} | {cells[0]} | {cells[1]} | {cells[2]} | {ratio} |"
            )

    lines.extend(
        [
            "",
            f"## 三、全量配置明细（{args.repeats} 次独立重复均值）",
            "",
            "| 编号 | 方案 | 内存形态 | Streams | 粒度(blk) | H2D | Kernel | Upload | Sync | 带宽 GB/s | Wall P50 (ms) | Submit P50 (ms) | Wait P50 (ms) | CPU P50 (ms) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sid in sorted(args.schemes):
        for mk in args.mem_modes:
            r = means.get((sid, mk))
            if not r:
                continue
            _, mlabel = MEM_MODES[mk]
            lines.append(
                f"| {sid} | {scheme_label(sid, args.blocks)} | {mlabel} | {r['streams']:.0f} | "
                f"{r['chunk_blocks']:.0f} | {r['h2d_calls']:.0f} | {r['kernel_calls']:.0f} | "
                f"{r['dst_upload_calls']:.0f} | {r['stream_sync_calls']:.0f} | {r['GBps']:.2f} | "
                f"{r['wall_p50_ms']:.3f} | {r['submit_p50_ms']:.3f} | {r['wait_p50_ms']:.3f} | "
                f"{r['cpu_p50_ms']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 四、NUMA 绑定与主数据区物理页分布核验",
            "",
            "| 配置 | 实际提交核 | `/proc/<pid>/numa_maps` 摘要 |",
            "|---|---:|---|",
        ]
    )
    for label, cpu_val, nmaps in numa_records:
        summary = "; ".join(nmaps) if nmaps else "未采集到"
        lines.append(f"| `{label}` | {cpu_val} | `{summary}` |")

    if failed:
        lines.extend(["", "## 五、未完成或失败的实验", "", *[f"- {v}" for v in failed]])

    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--numa-node", type=int, default=3)
    p.add_argument("--cpu", type=int, default=None)
    p.add_argument("--no-numa-bind", action="store_true")
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--schemes", type=int, nargs="+", choices=SCHEMES, default=list(SCHEMES))
    p.add_argument(
        "--mem-modes", nargs="+", choices=MEM_ORDER, default=["mallochost", "registerv2"]
    )
    p.add_argument("--scheme", type=int, choices=SCHEMES, help=argparse.SUPPRESS)
    p.add_argument("--mem-mode", choices=MEM_ORDER, help=argparse.SUPPRESS)
    p.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    p.add_argument("--lib", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()

    if (
        args.device < 0
        or args.warmup < 0
        or min(args.rounds, args.repeats) < 1
        or not 16 <= args.blocks <= 512
        or args.blocks % 16
        or len(set(args.schemes)) != len(args.schemes)
        or len(set(args.mem_modes)) != len(args.mem_modes)
    ):
        p.error("Invalid arguments: blocks must be 16..512 divisible by 16, unique schemes/mem-modes.")

    if args.scheme is not None:
        return run_child(args)

    selected_cpu = args.cpu
    node_cpus = []
    if not args.no_numa_bind:
        if selected_cpu is None:
            selected_cpu, node_cpus = select_idle_physical_cpu(args.numa_node)
        else:
            _, node_cpus = select_idle_physical_cpu(args.numa_node)

    out = Path(tempfile.mkdtemp(prefix="glm53-layer-triton-", dir=Path.cwd())).resolve()
    print(f"Results: {out}", flush=True)
    print(
        f"NUMA node={args.numa_node}, selected submitter CPU={selected_cpu}, "
        f"blocks={args.blocks}, no_numa_bind={args.no_numa_bind}",
        flush=True,
    )

    with (out / "environment.log").open("w", encoding="utf-8") as f:
        print("python:", sys.version, file=f)
        print("args:", vars(args), file=f)
        print(f"selected_cpu: {selected_cpu}", file=f)
        print(f"numa_node_cpus: {node_cpus}", file=f)
        for cmd in (
            ["git", "-C", str(HERE), "rev-parse", "HEAD"],
            ["lscpu"],
            ["numactl", "-H"],
            ["numactl", "-s"],
            ["npu-smi", "info", "-t", "topo"],
            ["npu-smi", "info"],
        ):
            if shutil.which(cmd[0]):
                print(f"\n=== {' '.join(cmd)} ===", file=f, flush=True)
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        status_file = Path("/proc/self/status")
        if status_file.is_file():
            print("\n=== /proc/self/status (affinity) ===", file=f)
            for line in status_file.read_text(errors="replace").splitlines():
                if line.startswith(("Cpus_allowed", "Mems_allowed")):
                    print(line, file=f)

    if args.lib:
        lib, cann = args.lib, None
    else:
        lib, cann = build(out, "glm53_layerwise_triton_compare")
    env = dict(os.environ, TASK_QUEUE_ENABLE="0", PYTHONDONTWRITEBYTECODE="1")
    if cann:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(cann / "lib64"), env.get("LD_LIBRARY_PATH")])
        )

    use_numactl = (not args.no_numa_bind) and shutil.which("numactl") is not None
    rows, failed, numa_records = [], [], []
    scheme_base = list(args.schemes)

    for repeat in range(1, args.repeats + 1):
        snap = snapshot_npu_smi(args.device)
        with (out / "environment.log").open("a", encoding="utf-8") as f:
            print(f"\n[repeat {repeat} start {time.strftime('%H:%M:%S')}] {snap}", file=f)

        if repeat % 2 == 1:
            shift = ((repeat - 1) // 2) % len(scheme_base)
            scheme_order = scheme_base[shift:] + scheme_base[:shift]
        else:
            scheme_order = list(reversed(scheme_base))

        for s_idx, sid in enumerate(scheme_order):
            slug, _, _, _ = SCHEMES[sid]
            m_rot = (s_idx + repeat - 1) % len(args.mem_modes)
            mem_order = args.mem_modes[m_rot:] + args.mem_modes[:m_rot]
            for mk in mem_order:
                label = f"s{sid}-{slug}-{mk}-r{repeat}"
                print(label, flush=True)
                cmd = []
                if use_numactl:
                    cmd.extend(["numactl", f"--membind={args.numa_node}"])
                    if selected_cpu is not None:
                        cmd.append(f"--physcpubind={selected_cpu}")
                cmd.extend(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--lib",
                        str(lib),
                        "--scheme",
                        str(sid),
                        "--mem-mode",
                        mk,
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
                )
                if selected_cpu is not None and not args.no_numa_bind:
                    cmd.extend(["--cpu", str(selected_cpu)])

                log_path = out / f"{label}.log"
                with log_path.open("w", encoding="utf-8") as log_f:
                    print("cmd:", " ".join(cmd), file=log_f, flush=True)
                    rc = subprocess.run(
                        cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT
                    ).returncode
                text = log_path.read_text(encoding="utf-8", errors="replace")
                numa_info = parse_numa_summary(text)
                if repeat == 1:
                    numa_records.append(
                        (f"s{sid}-{slug}-{mk}", numa_info["submit_cpu"], numa_info["numa_maps"])
                    )
                payload = [
                    line[len("samples=") :]
                    for line in text.splitlines()
                    if line.startswith("samples=")
                ]
                if rc or len(payload) != 1 or "verification passed" not in text:
                    err_lines = [
                        ln.strip()
                        for ln in text.splitlines()
                        if "failed:" in ln or "Error:" in ln
                    ]
                    if not err_lines:
                        err_lines = [
                            ln.strip() for ln in text.splitlines()[-6:] if ln.strip()
                        ]
                    err_tail = " | ".join(err_lines[-4:])
                    failed.append(f"{label}.log (exit {rc}): {err_tail}")
                    print("FAILED", failed[-1], flush=True)
                    continue
                samples = json.loads(payload[0])
                save(out / f"{label}.csv", samples)
                summary_row = summarize_repeat(samples, numa_info)
                rows.append(summary_row)
                save(out / "summary.csv", rows)
                print(
                    f"  verified {summary_row['GBps']:.2f} GB/s | "
                    f"wall={summary_row['wall_p50_ms']:.3f} ms "
                    f"(submit={summary_row['submit_p50_ms']:.3f}, "
                    f"wait={summary_row['wait_p50_ms']:.3f}, "
                    f"cpu={summary_row['cpu_p50_ms']:.3f})",
                    flush=True,
                )

    means = {}
    for sid in sorted(args.schemes):
        for mk in args.mem_modes:
            group = [r for r in rows if r["scheme_id"] == sid and r["mem_mode"] == mk]
            if len(group) != args.repeats:
                continue
            r0 = group[0]
            means[(sid, mk)] = {
                k: (
                    v
                    if k in ("scheme", "mem_mode", "numa_maps")
                    else statistics.mean(r[k] for r in group)
                )
                for k, v in r0.items()
                if k != "repeat"
            }

    if means:
        save(out / "means.csv", list(means.values()))
    with (out / "environment.log").open("a", encoding="utf-8") as f:
        print("\n=== Per-configuration /proc/<pid>/numa_maps (repeat 1) ===", file=f)
        for label, cpu_val, nmaps in numa_records:
            print(f"{label} (cpu={cpu_val}): {' ; '.join(nmaps)}", file=f)

    write_report(out, rows, means, failed, args, selected_cpu, numa_records)
    print("Results:", out, flush=True)
    if failed:
        raise SystemExit("Incomplete experiments:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
