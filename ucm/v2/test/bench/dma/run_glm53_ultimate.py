# SPDX-License-Identifier: Apache-2.0
"""Suzhou 22 A5 GLM-5.3 Ultimate Symmetric Benchmark (Whole + Layerwise, 7 schemes x 2 modes = 14 cases)."""
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_dma_v2 import COUNTS, IOS, TIMES, select_node3_cpus
from run_glm53_dma_v3 import expected_david_waves
from run_glm53_followup import ERRORS, HUGE_PAGES, huge_available
from run_glm53_sweep import Case, FIELDS, PAYLOAD_PER_BLOCK, build, execute, save

BLOCKS = 512
LAYERS = 78
LAYER_PER_BLK_OPS = BLOCKS * LAYERS  # 39,936


@dataclass(frozen=True)
class UltimateSpec:
    scheme: str
    label: str
    form: str
    engine: str  # "native" | "direct" | "david"
    mode: str    # "whole" | "layer"
    per_block: bool
    parallel: int  # 4 streams or 4/8 SQs
    nb_poll: bool = False

    @property
    def name(self):
        return f"{self.scheme}-{self.mode}"


def build_specs(modes=("whole", "layer"), david_nb_only=False):
    if david_nb_only:
        templates = (
            ("david-agg-nb-4sq", "David SDMA (4 SQ)", "聚合 (非阻塞 CQE)", "david", False, 4, True),
            ("david-agg-nb-8sq", "David SDMA (8 SQ)", "聚合 (非阻塞 CQE)", "david", False, 8, True),
        )
    else:
        templates = (
            ("acl-agg-4s", "原生 ACL (4 Stream)", "聚合 (Stream Sync)", "native", False, 4, False),
            ("acl-perblk-4s", "原生 ACL (4 Stream)", "不聚合 (StoreV2 Event)", "native", True, 4, False),
            ("kernel-agg-4s", "Ascend C Kernel (4 Stream)", "聚合 (Stream Sync)", "direct", False, 4, False),
            ("kernel-perblk-4s", "Ascend C Kernel (4 Stream)", "不聚合 (StoreV2 Event)", "direct", True, 4, False),
            ("david-agg-4sq", "David SDMA (4 SQ)", "聚合 (波/层尾 CQE)", "david", False, 4, False),
            ("david-perblk-4sq", "David SDMA (4 SQ)", "不聚合 (逐 Block CQE)", "david", True, 4, False),
            ("david-agg-8sq", "David SDMA (8 SQ)", "聚合 (波/层尾 CQE)", "david", False, 8, False),
        )
    out = []
    for mode in modes:
        for scheme, label, form, engine, per_block, parallel, nb_poll in templates:
            out.append(UltimateSpec(scheme, label, form, engine, mode, per_block, parallel, nb_poll))
    return tuple(out)


def expected_david_v4(spec):
    if spec.mode == "whole":
        if spec.per_block:
            # 120 SQE/block, max 8 blocks/SQ => 32 blocks/wave across 4 SQs => 16 waves, 512 per-block CQEs.
            return 16, BLOCKS, BLOCKS, BLOCKS + 64
        drains, reports = expected_david_waves(spec.parallel, IOS)
        min_calls = IOS // 256
        return drains, reports, min_calls, min_calls + reports + 16
    # Layerwise: 57 shared (512 ops) + 21 full (1536 ops); both fit in 1 wave for 4 or 8 SQs.
    drains = LAYERS
    if spec.per_block:
        return drains, LAYER_PER_BLK_OPS, LAYER_PER_BLK_OPS, LAYER_PER_BLK_OPS + 128
    reports = LAYERS * spec.parallel
    # Aggregated layerwise with batch=256:
    # 4 SQ: shared 128 SQE/SQ (1 send) => 57*4=228; full 384 SQE/SQ (2 sends) => 21*4*2=168; total=396
    # 8 SQ: shared 64 SQE/SQ (1 send) => 57*8=456; full 192 SQE/SQ (1 send) => 21*8=168; total=624
    per_shared = 512 // spec.parallel
    per_full = 1536 // spec.parallel
    min_calls = (
        57 * spec.parallel * math.ceil(per_shared / 256)
        + 21 * spec.parallel * math.ceil(per_full / 256)
    )
    return drains, reports, min_calls, min_calls + reports + 16


def decode_v4(spec, text, rounds):
    lines = text.splitlines()
    if f"verified={spec.engine}" not in lines:
        raise ValueError("missing verification")
    expected_cfg = f"v4_config mode={spec.mode} per_block={int(spec.per_block)} engine={spec.engine}"
    if expected_cfg not in lines or "host_mem=2m-both " not in text:
        raise ValueError("unexpected v4 configuration or host memory")
    if spec.engine == "david":
        david_cfg = f"rt_sq=1 retry=1 head_update=64 queues={spec.parallel}"
        if "david_sdma=1 " not in text or "sqe_type=11" not in text or david_cfg not in text:
            raise ValueError("unexpected David A3 configuration")
        if spec.nb_poll and "nb_poll=1" not in text:
            raise ValueError("missing nb_poll=1 confirmation")

    sample_lines = [l[7:].split(",") for l in lines if l.startswith("sample=")]
    t4_lines = [l[10:].split(",") for l in lines if l.startswith("timing_v4=")]
    if len(sample_lines) != rounds or len(t4_lines) != rounds:
        raise ValueError(f"expected {rounds} sample/timing_v4 lines, got {len(sample_lines)}/{len(t4_lines)}")

    q_lines = [l.split("=")[1].split(",") for l in lines if l.startswith("queue_sample=")]
    r_lines = [l.split("=")[1].split(",") for l in lines if l.startswith("david_retries=")]
    if spec.engine == "david" and (len(q_lines) != rounds or len(r_lines) != rounds):
        raise ValueError("missing David queue_sample or david_retries lines")

    n_groups = LAYERS if spec.mode == "layer" else 1
    per_blk_total = BLOCKS * n_groups
    rows = []
    for i in range(rounds):
        sf = sample_lines[i]
        tf = t4_lines[i]
        if len(sf) != len(FIELDS) or len(tf) != 12:
            raise ValueError("bad sample or timing_v4 field count")
        vals = [int(sf[0]), *map(float, sf[1:6]), *map(int, sf[6:])]
        row = dict(zip(FIELDS, vals))
        if row["round"] != i or int(tf[0]) != i or row["cpu"] != 288:
            raise ValueError("round index or CPU mismatch")
        if row["bytes"] != BLOCKS * PAYLOAD_PER_BLOCK or row["ios"] != IOS:
            raise ValueError("bytes or ios mismatch")

        wall, sub_w, wait_w, sub_c, wait_c, tot_c = map(float, tf[1:7])
        records, queries, ev_syncs = map(int, tf[7:10])
        inner_w, inner_c = map(float, tf[10:12])
        if any(not math.isfinite(x) for x in (wall, sub_w, wait_w, sub_c, wait_c, tot_c, inner_w, inner_c)):
            raise ValueError("non-finite v4 timing")
        if (wall <= 0 or sub_w < -1e-4 or wait_w < -1e-4 or sub_c < -1e-3 or wait_c < -1e-3 or
                abs((sub_w + wait_w) - wall) > 1e-3 or abs((sub_c + wait_c) - tot_c) > 1e-2):
            raise ValueError(f"inconsistent v4 timing: wall={wall} sub_w={sub_w} wait_w={wait_w} sub_c={sub_c} wait_c={wait_c} tot_c={tot_c}")

        row.update(
            wall_ms=wall,
            submit_wall_ms=max(0.0, sub_w),
            wait_wall_ms=max(0.0, wait_w),
            submit_cpu_ms=max(0.0, sub_c),
            wait_cpu_ms=max(0.0, wait_c),
            total_cpu_ms=max(0.0, tot_c),
            records=records,
            event_queries=queries,
            event_syncs=ev_syncs,
            inner_wall_ms=max(0.0, inner_w),
            inner_cpu_ms=max(0.0, inner_c),
            convert_ms=0.0,
            send_ms=0.0,
            capacity_ms=0.0,
            inner_ms=max(0.0, inner_w),
            descriptors=0,
            send_calls=0,
            drains=n_groups,
            reports=0,
            retries=0,
        )

        if spec.engine == "native":
            if row["h2d"] != IOS or row["launch"] != 0 or row["upload"] != 0:
                raise ValueError("unexpected ACL counts")
            if spec.per_block:
                if row["sync"] != 0 or records != per_blk_total or ev_syncs != per_blk_total or queries < per_blk_total:
                    raise ValueError(f"ACL per-block event mismatch: rec={records} sync={ev_syncs} q={queries}")
            else:
                if row["sync"] != spec.parallel * n_groups or records != 0 or ev_syncs != 0:
                    raise ValueError("ACL aggregated sync mismatch")
        elif spec.engine == "direct":
            if row["h2d"] != 0:
                raise ValueError("unexpected Kernel h2d")
            if spec.per_block:
                if (row["upload"] != per_blk_total or row["launch"] != per_blk_total or
                        row["sync"] != 0 or records != per_blk_total or
                        ev_syncs != per_blk_total or queries < per_blk_total):
                    raise ValueError(
                        f"Kernel per-block mismatch: up={row['upload']} launch={row['launch']} "
                        f"rec={records} sync={ev_syncs} q={queries}"
                    )
            else:
                exp = spec.parallel * n_groups
                if (row["upload"] != exp or row["launch"] != exp or
                        row["sync"] != exp or records != 0 or ev_syncs != 0):
                    raise ValueError("Kernel aggregated counts mismatch")
        elif spec.engine == "david":
            qf, rf = q_lines[i], r_lines[i]
            if len(qf) != 9 or int(qf[0]) != i or len(rf) != 2 or int(rf[0]) != i:
                raise ValueError("bad David queue_sample/retries line")
            row.update(zip(TIMES, map(float, qf[1:5])))
            row.update(zip(COUNTS, map(int, qf[5:])))
            row["retries"] = int(rf[1])
            exp_drains, exp_reports, min_calls, max_calls = expected_david_v4(spec)
            if (row["descriptors"] != IOS or row["queues"] != spec.parallel or
                    row["drains"] != exp_drains or row["reports"] != exp_reports or
                    not (min_calls <= row["send_calls"] <= max_calls)):
                raise ValueError(
                    f"David v4 mismatch: desc={row['descriptors']} q={row['queues']}/{spec.parallel} "
                    f"drains={row['drains']}/{exp_drains} reports={row['reports']}/{exp_reports} "
                    f"calls={row['send_calls']} not in [{min_calls},{max_calls}]"
                )
            if spec.per_block and ev_syncs != per_blk_total:
                raise ValueError(f"David per-block retire mismatch: {ev_syncs} != {per_blk_total}")
            if not spec.per_block and ev_syncs != 0:
                raise ValueError("David aggregated should have 0 per-block retires")
        rows.append(row)
    return rows


def summarize_repeat(rows):
    walls = sorted(r["wall_ms"] for r in rows)
    total_bytes = sum(r["bytes"] for r in rows)
    total_wall = sum(r["wall_ms"] for r in rows)
    total_cpu = sum(r["total_cpu_ms"] for r in rows)
    out = {
        "total_bytes": total_bytes,
        "total_wall_ms": total_wall,
        "total_cpu_sum_ms": total_cpu,
        "GBps": total_bytes / total_wall / 1e6,
        "avg_cores": total_cpu / total_wall,
        "wall_p50_ms": statistics.median(r["wall_ms"] for r in rows),
        "wall_p95_ms": walls[math.ceil(0.95 * len(walls)) - 1],
        "submit_wall_p50_ms": statistics.median(r["submit_wall_ms"] for r in rows),
        "wait_wall_p50_ms": statistics.median(r["wait_wall_ms"] for r in rows),
        "submit_cpu_p50_ms": statistics.median(r["submit_cpu_ms"] for r in rows),
        "wait_cpu_p50_ms": statistics.median(r["wait_cpu_ms"] for r in rows),
        "total_cpu_p50_ms": statistics.median(r["total_cpu_ms"] for r in rows),
        "inner_wall_p50_ms": statistics.median(r["inner_wall_ms"] for r in rows),
        "h2d": statistics.mean(r["h2d"] for r in rows),
        "upload": statistics.mean(r["upload"] for r in rows),
        "launch": statistics.mean(r["launch"] for r in rows),
        "sync": statistics.mean(r["sync"] for r in rows),
        "send_calls": statistics.mean(r["send_calls"] for r in rows),
        "records": statistics.mean(r["records"] for r in rows),
        "event_queries": statistics.mean(r["event_queries"] for r in rows),
        "event_syncs": statistics.mean(r["event_syncs"] for r in rows),
        "drains": statistics.mean(r["drains"] for r in rows),
        "reports": statistics.mean(r["reports"] for r in rows),
        "retries": statistics.mean(r["retries"] for r in rows),
    }
    return out


def aggregate_v4(summary, specs_by_name):
    means = []
    for name in dict.fromkeys(r["case"] for r in summary):
        rows = [r for r in summary if r["case"] == name]
        if sorted(r["repeat"] for r in rows) != [0, 1, 2]:
            continue
        spec = specs_by_name[name]
        tot_bytes = sum(r["total_bytes"] for r in rows)
        tot_wall = sum(r["total_wall_ms"] for r in rows)
        tot_cpu = sum(r["total_cpu_sum_ms"] for r in rows)
        agg = {
            "case": name,
            "scheme": spec.scheme,
            "label": spec.label,
            "form": spec.form,
            "mode": spec.mode,
            "GBps": tot_bytes / tot_wall / 1e6,
            "avg_cores": tot_cpu / tot_wall,
        }
        for key in rows[0]:
            if key in ("case", "repeat", "total_bytes", "total_wall_ms", "total_cpu_sum_ms", "GBps", "avg_cores"):
                continue
            agg[key] = statistics.mean(r[key] for r in rows)
        means.append(agg)
    return means


class Runner:
    def __init__(self, out, cann, modes=("whole", "layer"), david_nb_only=False):
        self.out, self.cann = out, cann
        self.specs = build_specs(modes, david_nb_only=david_nb_only)
        self.specs_by_name = {s.name: s for s in self.specs}
        self.binaries = {}
        self.status, self.raw, self.summary = [], [], []

    def mark(self, name, phase, status, reason="", log=""):
        print(name, phase, status, reason, flush=True)
        self.status.append(dict(case=name, phase=phase, status=status, reason=reason, log=log))
        save(self.out / "status.csv", self.status)
        return status == "ok"

    def run_one(self, spec, rep=-1):
        phase = "trace" if rep < 0 else f"repeat-{rep}"
        log = self.out / f"{spec.name}-{phase}.log"
        warm, rounds = (0, 1) if rep < 0 else (5, 20)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}
        env.update(
            GLM53_TIMING_V4="1",
            GLM53_STRICT="1",
        )
        if spec.per_block:
            env["GLM53_PER_BLOCK"] = "1"
        if rep < 0:
            env["GLM53_TRACE"] = "1"
        if spec.engine == "david":
            env.update(
                GLM53_WINDOW="1",
                GLM53_QUEUE="256",
                GLM53_CQE="1",
                GLM53_DAVID_RETRY="1",
                GLM53_DAVID_HEAD_UPDATE="64",
                GLM53_DAVID_RT_SQ="1",
                GLM53_DAVID_QUEUES=str(spec.parallel),
            )
            if spec.nb_poll:
                env["GLM53_DAVID_NB_POLL"] = "1"
            streams, dim = 0, 0
        elif spec.engine == "direct":
            streams, dim = spec.parallel, 32
        else:
            streams, dim = spec.parallel, 0
        argv = [
            "numactl", "--physcpubind=288", "--membind=3", str(self.binaries[spec.engine]),
            "0", "3", str(BLOCKS), str(warm), str(rounds), str(max(rep, 0)),
            spec.engine, "2m-both", spec.mode, str(streams), str(dim), "0",
        ]
        try:
            text = execute(argv, log, 600, env)
            rows = decode_v4(spec, text, rounds)
            if rep >= 0:
                meta = dict(case=spec.name, repeat=rep)
                self.summary.append({**meta, **summarize_repeat(rows)})
                self.raw.extend({**meta, **row} for row in rows)
                save(self.out / "rounds.csv", self.raw)
                save(self.out / "summary.csv", self.summary)
        except ERRORS as exc:
            return self.mark(spec.name, phase, "failed", str(exc), log.name)
        return self.mark(spec.name, phase, "ok", log=log.name)

    def bench_one(self, spec):
        if self.run_one(spec):
            for rep in range(3):
                if not self.run_one(spec, rep=rep):
                    return False
            return True
        return False

    def start(self):
        needed = dict.fromkeys(s.engine for s in self.specs)
        build_specs_map = {
            "native": Case("native", "2m-both", streams=4),
            "direct": Case("direct", "2m-both", streams=4, dim=32, tile=32, buffers=1),
            "david": Case("david", "2m-both", streams=0),
        }
        for engine in needed:
            build_case = build_specs_map[engine]
            try:
                self.binaries[engine] = build(build_case, self.out, self.cann)
            except ERRORS as exc:
                self.mark(engine, "build", "failed", str(exc), f"build-{engine}.log")

        for spec in self.specs:
            if spec.engine not in self.binaries:
                self.mark(spec.name, "trace", "skipped", f"{spec.engine} build failed")
                continue
            self.bench_one(spec)

        means = aggregate_v4(self.summary, self.specs_by_name)
        if means:
            save(self.out / "means.csv", means)
        self.report(means)
        print(f"output={self.out} complete={len(means)}/{len(self.specs)} samples={len(self.raw)}")
        return 2 if any(r["status"] != "ok" for r in self.status) else 0

    def report(self, means):
        lines = [
            "# Suzhou 22 · GLM-5.3 H2D Ultimate Symmetric Comparison (Whole + Layerwise)",
            "Unified conditions: Device 0 (Ascend950DT), NUMA 3, CPU 288, mmap 2 MiB + PINNED | MAPPED, 512 blocks × 78 layers = 61,440 tensors (3,535,011,840 B/round).",
            "Unified metrics: GB/s = total_bytes / total_wall_ms (all 60 formal rounds across 3 repeats); Avg Cores = total_cpu_ms / total_wall_ms; Wall/Submit/Wait/CPU P50 in ms.",
            "Submit Wall & Submit CPU strictly exclude all explicit sync/poll/drain waits; Wait Wall & Wait CPU include both end-of-group waits and internal wave drains.",
            "",
        ]
        header = (
            "|方案|调度形态|GB/s|Wall P50|P95|Submit Wall|Wait Wall|Submit CPU|Wait CPU|Total CPU|平均核数|提交/上传/发核|Sync/CQE|查询次数|"
        )
        sep = "|---|---|" + "---:|" * 12

        def fmt_ops(m):
            if m["scheme"].startswith("acl-"):
                return f"{int(round(m['h2d']))} H2D"
            if m["scheme"].startswith("kernel-"):
                return f"{int(round(m['upload']))} up / {int(round(m['launch']))} lnch"
            return f"{m['send_calls']:.0f} send"

        def fmt_sync(m):
            if m["scheme"].startswith("david-"):
                return f"{int(round(m['reports']))} CQE"
            if m["records"] > 0:
                return f"{int(round(m['records']))} Ev"
            return f"{int(round(m['sync']))} Sync"

        for mode, title in (("whole", "## 一、整存取（Whole-Block，64K 一次性加载）"),
                            ("layer", "## 二、Layerwise（78 层逐层加载、逐层同步）")):
            sub = [m for m in means if m["mode"] == mode]
            if not sub:
                continue
            lines += [title, "", header, sep]
            for m in sub:
                lines.append(
                    f"|{m['label']}|{m['form']}|{m['GBps']:.3f}|{m['wall_p50_ms']:.3f}|{m['wall_p95_ms']:.3f}|"
                    f"{m['submit_wall_p50_ms']:.3f}|{m['wait_wall_p50_ms']:.3f}|{m['submit_cpu_p50_ms']:.3f}|"
                    f"{m['wait_cpu_p50_ms']:.3f}|{m['total_cpu_p50_ms']:.3f}|{m['avg_cores']:.3f}|"
                    f"{fmt_ops(m)}|{fmt_sync(m)}|{m['event_queries']:.0f}|"
                )
            lines.append("")

        lines += ["## 三、状态与诊断", ""]
        for r in self.status:
            if r["status"] != "ok" or r["phase"] == "trace":
                lines.append("- {case} {phase} {status} {reason} {log}".format(**r))
        (self.out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--david-nb-retest", action="store_true",
                   help="only retest David aggregated 4/8 SQ with non-blocking CQE polling (4 cases)")
    p.add_argument("--mode", nargs="+", choices=("whole", "layer"), default=["whole", "layer"])
    a = p.parse_args()
    specs = build_specs(a.mode, david_nb_only=a.david_nb_retest)
    if a.dry_run:
        for s in specs:
            print(f"{s.name:24s} engine={s.engine:6s} parallel={s.parallel} per_block={int(s.per_block)} nb_poll={int(s.nb_poll)}")
        print(f"Total cases: {len(specs)}")
        return 0
    if not shutil.which("numactl"):
        p.error("numactl is required")
    try:
        cpus = select_node3_cpus(1)
    except ValueError as exc:
        p.error(str(exc))
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann-9.3.0.P257", "/usr/local/Ascend/cann/latest"]
    cann = next((Path(x) for x in roots if x and (Path(x) / "include/acl/acl_rt.h").exists()
                 and (Path(x) / "lib64/libacl_rt.so").exists()), None)
    if not cann:
        p.error("source CANN set_env.sh")
    pages, info = huge_available(3)
    print("HugeTLB", info, "cpu=", cpus, flush=True)
    if pages < HUGE_PAGES:
        p.error(f"need {HUGE_PAGES} free 2 MiB pages on node 3")
    prefix = "glm53-david-nb-" if a.david_nb_retest else "glm53-ultimate-"
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=Path.cwd()))
    print(f"output={out}", flush=True)
    with (out / "environment.log").open("w") as log:
        print(cann, info, "cpu=", cpus, file=log, flush=True)
        for cmd in (["git", "rev-parse", "HEAD"], ["uname", "-a"], ["g++", "--version"],
                    ["bisheng", "--version"], ["numactl", "-H"], ["npu-smi", "info"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return Runner(out, cann, modes=a.mode, david_nb_only=a.david_nb_retest).start()


if __name__ == "__main__":
    raise SystemExit(main())
