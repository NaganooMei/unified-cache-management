# SPDX-License-Identifier: Apache-2.0
"""Suzhou 22 A5 hardware DMA v3 ceiling suite (David A3 multi-SQ 1/2/4/8 & Mooncake 64blk MT 1/4/8)."""
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from run_glm53_dma_v2 import COUNTS, IOS, TIMES, UbSpec, aggregate, decode_ub, select_node3_cpus, stats
from run_glm53_followup import ERRORS, HUGE_PAGES, huge_available
from run_glm53_sweep import Case, build, execute, parse, save

WINDOW_64BLK = 64 * 120  # 7,680 IO (960 WQE/shard across 8 shards)


@dataclass(frozen=True)
class DavidV3Spec:
    name: str
    queues: int
    batch: int = 256
    retry: bool = True
    head_update: int = 64
    rt_sq: bool = True


DAVID_V3_SPECS = (
    DavidV3Spec("david-a3-q1-b256", queues=1),
    DavidV3Spec("david-a3-q2-b256", queues=2),
    DavidV3Spec("david-a3-q4-b256", queues=4),
    DavidV3Spec("david-a3-q8-b256", queues=8),
)

UB_V3_SPECS = (
    UbSpec("ub-64blk-cqe-t1", window=WINDOW_64BLK, threads=1, cqe=True),
    UbSpec("ub-64blk-cqe-t4", window=WINDOW_64BLK, threads=4, cqe=True),
    UbSpec("ub-64blk-cqe-t8", window=WINDOW_64BLK, threads=8, cqe=True),
)


def expected_david_waves(queues, total_ios=IOS):
    wave_cap = queues * 1024
    drains = 0
    reports = 0
    for wave_start in range(0, total_ios, wave_cap):
        wave_ops = min(total_ios - wave_start, wave_cap)
        drains += 1
        reports += min(queues, wave_ops)
    return drains, reports


def decode_david_v3(case, text, spec, rounds):
    rows = parse(case, text, 512, rounds, 288, david_queues=spec.queues)
    extra = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("queue_sample=")]
    retry_lines = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("david_retries=")]
    if len(extra) != rounds or len(retry_lines) != rounds:
        raise ValueError("missing David queue_sample or david_retries lines")
    expected_drains, expected_reports = expected_david_waves(spec.queues)
    min_calls = IOS // spec.batch
    # Runtime SQ depth (e.g. 2049) is not a multiple of 256, so ring-wrap flushes can add <= 1 send per slice.
    max_calls = min_calls + expected_reports + 16
    for i, (row, fields, rfields) in enumerate(zip(rows, extra, retry_lines)):
        if len(fields) != 9 or int(fields[0]) != i or len(rfields) != 2 or int(rfields[0]) != i:
            raise ValueError("bad David queue sample")
        row.update(zip(TIMES, map(float, fields[1:5])))
        row.update(zip(COUNTS, map(int, fields[5:])))
        row["retries"] = int(rfields[1])
        row["other_ms"] = row["submit_ms"] - sum(row[k] for k in TIMES)
        if any(not math.isfinite(row[k]) or row[k] < -1e-4 for k in TIMES + ("other_ms",)):
            raise ValueError("overlapping David timers")
        if (row["descriptors"] != IOS or not (min_calls <= row["send_calls"] <= max_calls) or
                row["drains"] != expected_drains or row["reports"] != expected_reports or
                row["queues"] != spec.queues):
            raise ValueError(
                f"David count mismatch desc={row['descriptors']} calls={row['send_calls']} "
                f"drains={row['drains']}/{expected_drains} reports={row['reports']}/{expected_reports} "
                f"queues={row['queues']}/{spec.queues}"
            )
        row["sq_send"] = row["send_calls"]
    return rows


class Runner:
    def __init__(self, out, cann, suites=("david", "ub"), cpus_fn=select_node3_cpus):
        self.out, self.cann, self.suites, self.cpus_fn = out, cann, tuple(suites), cpus_fn
        self.binaries = {}
        self.status, self.raw, self.summary = [], [], []

    def mark(self, name, phase, status, reason="", log=""):
        print(name, phase, status, reason, flush=True)
        self.status.append(dict(case=name, phase=phase, status=status, reason=reason, log=log))
        save(self.out / "status.csv", self.status)
        return status == "ok"

    def run_david(self, spec, rep=-1):
        case = Case("david", "2m-both", streams=0)
        phase = "trace" if rep < 0 else f"repeat-{rep}"
        log = self.out / f"{spec.name}-{phase}.log"
        warm, rounds = (0, 1) if rep < 0 else (5, 20)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}
        env.update(
            GLM53_WINDOW="1",
            GLM53_STRICT="1",
            GLM53_QUEUE=str(spec.batch),
            GLM53_CQE="1",
            GLM53_DAVID_QUEUES=str(spec.queues),
        )
        if spec.retry:
            env["GLM53_DAVID_RETRY"] = "1"
        if spec.head_update:
            env["GLM53_DAVID_HEAD_UPDATE"] = str(spec.head_update)
        if spec.rt_sq:
            env["GLM53_DAVID_RT_SQ"] = "1"
        if rep < 0:
            env["GLM53_TRACE"] = "1"
        argv = [
            "numactl", "--physcpubind=288", "--membind=3", str(self.binaries["david"]),
            "0", "3", "512", str(warm), str(rounds), str(max(rep, 0)), "david", case.mem,
            "whole", "0", "0", "0",
        ]
        try:
            text = execute(argv, log, 420, env)
            expected_cfg = (
                f"rt_sq={int(spec.rt_sq)} retry={int(spec.retry)} "
                f"head_update={spec.head_update} queues={spec.queues}"
            )
            if (f"queue_probe={spec.batch}" not in text.splitlines() or "host_mem=2m-both " not in text or
                    expected_cfg not in text or f"window=1 strict=1 trace={int(rep < 0)}" not in text):
                raise ValueError("unexpected David v3 configuration or verification settings")
            rows = decode_david_v3(case, text, spec, rounds)
            if rep >= 0:
                meta = dict(case=spec.name, repeat=rep)
                self.summary.append({**meta, **stats(rows)})
                self.raw.extend({**meta, **row} for row in rows)
                save(self.out / "rounds.csv", self.raw)
                save(self.out / "summary.csv", self.summary)
        except ERRORS as exc:
            return self.mark(spec.name, phase, "failed", str(exc), log.name)
        return self.mark(spec.name, phase, "ok", log=log.name)

    def run_ub(self, spec, rep=-1):
        case = Case("hal", "2m-both", streams=0)
        phase = "trace" if rep < 0 else f"repeat-{rep}"
        log = self.out / f"{spec.name}-{phase}.log"
        warm, rounds = (0, 1) if rep < 0 else (5, 20)
        cpus = self.cpus_fn(spec.threads)
        cpu_csv = ",".join(map(str, cpus))
        env = {k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}
        env.update(
            GLM53_WINDOW="1",
            GLM53_STRICT="1",
            GLM53_QUEUE=str(spec.window),
            GLM53_UB_THREADS=str(spec.threads),
            GLM53_UB_CPUS=cpu_csv,
        )
        if spec.cqe:
            env["GLM53_UB_CQE"] = "1"
        if rep < 0:
            env["GLM53_TRACE"] = "1"
        argv = [
            "numactl", f"--physcpubind={cpu_csv}", "--membind=3", str(self.binaries["hal"]),
            "0", "3", "512", str(warm), str(rounds), str(max(rep, 0)), "hal", case.mem,
            "whole", "0", "0", "0",
        ]
        try:
            text = execute(argv, log, 420, env)
            expected_cfg = f"ub_config threads={spec.threads} cqe={int(spec.cqe)} main_cpu=288"
            if (f"queue_probe={spec.window}" not in text.splitlines() or "host_mem=2m-both " not in text or
                    expected_cfg not in text or f"window=1 strict=1 trace={int(rep < 0)}" not in text):
                raise ValueError("unexpected UB DMA v3 configuration or verification settings")
            rows = decode_ub(case, text, spec, rounds)
            if rep >= 0:
                meta = dict(case=spec.name, repeat=rep)
                self.summary.append({**meta, **stats(rows)})
                self.raw.extend({**meta, **row} for row in rows)
                save(self.out / "rounds.csv", self.raw)
                save(self.out / "summary.csv", self.summary)
        except ERRORS as exc:
            return self.mark(spec.name, phase, "failed", str(exc), log.name)
        return self.mark(spec.name, phase, "ok", log=log.name)

    def bench_david(self, spec):
        if self.run_david(spec):
            ok = True
            for rep in range(3):
                if not self.run_david(spec, rep=rep):
                    ok = False
                    break
            return ok
        return False

    def bench_ub(self, spec):
        if self.run_ub(spec):
            ok = True
            for rep in range(3):
                if not self.run_ub(spec, rep=rep):
                    ok = False
                    break
            return ok
        return False

    def start(self):
        engines = []
        if "david" in self.suites:
            engines.append("david")
        if "ub" in self.suites:
            engines.append("hal")
        for engine in engines:
            try:
                self.binaries[engine] = build(Case(engine, "2m-both", streams=0), self.out, self.cann)
            except ERRORS as exc:
                self.mark(engine, "build", "failed", str(exc), f"build-{engine}.log")

        if "david" in self.binaries:
            q1 = DAVID_V3_SPECS[0]
            if self.bench_david(q1):
                for spec in DAVID_V3_SPECS[1:]:
                    self.bench_david(spec)
            else:
                for spec in DAVID_V3_SPECS[1:]:
                    self.mark(spec.name, "trace", "skipped", "David A3 q1 baseline failed")

        if "hal" in self.binaries:
            t1 = UB_V3_SPECS[0]
            if self.bench_ub(t1):
                for spec in UB_V3_SPECS[1:]:
                    self.bench_ub(spec)
            else:
                for spec in UB_V3_SPECS[1:]:
                    self.mark(spec.name, "trace", "skipped", "UB 64blk t1 CQE failed verification")

        means = aggregate(self.summary)
        if means:
            save(self.out / "means.csv", means)
        self.report(means)
        expected = (len(DAVID_V3_SPECS) if "david" in self.suites else 0) + (
            len(UB_V3_SPECS) if "ub" in self.suites else 0
        )
        print(f"output={self.out} complete={len(means)}/{expected} samples={len(self.raw)}")
        return 2 if any(r["status"] != "ok" for r in self.status) else 0

    def report(self, means):
        lines = [
            "# Suzhou 22 · GLM-5.3 Hardware DMA v3 Ceiling (David A3 Multi-SQ & Mooncake 64blk MT)",
            "2 MiB HugeTLB + PINNED | MAPPED, NPU 0, NUMA 3, main CPU 288. 512 blocks, 61,440 tensors.",
            "Means of 3 repeats (5 warmup + 20 verified rounds each). Timings in ms, median per repeat.",
            "CPU is cumulative thread CPU time across main + all worker threads.",
            "Topic A (David A3): RuntimeSQ + retry + headUpdate(64) + batch=256 across 1 / 2 / 4 / 8 parallel SQs (single CPU 288).",
            "Topic B (Mooncake): 64-block window (7,680 IO = 960 WQE/shard) + strict CQE across 1 / 4 / 8 pinned NUMA-3 threads.",
            "",
            "|Case|GB/s|Wall P50|P95|Submit|Convert|Send|Capacity|Inner drain|Other|Wait|CPU(cum)|Drains|Sends|CQEs|Retries|",
            "|---|" + "---:|" * 15,
        ]
        keys = ("GBps", "wall_p50_ms", "wall_p95_ms", "submit_p50_ms", "convert_p50_ms",
                "send_p50_ms", "capacity_p50_ms", "inner_p50_ms", "other_p50_ms", "wait_p50_ms",
                "cpu_p50_ms", "drains", "send_calls", "reports", "retries")
        for m in means:
            lines.append(f"|{m['case']}|" + "|".join(f"{m[k]:.3f}" for k in keys) + "|")
        lines += ["", "## Status & Diagnostics", ""]
        for r in self.status:
            if r["status"] != "ok" or r["phase"] == "trace":
                lines.append("- {case} {phase} {status} {reason} {log}".format(**r))
        (self.out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--suite", nargs="+", choices=("david", "ub"), default=["david", "ub"])
    a = p.parse_args()
    if a.dry_run:
        if "david" in a.suite:
            print("Topic A (David A3 multi-SQ):", [s.name for s in DAVID_V3_SPECS])
        if "ub" in a.suite:
            print("Topic B (Mooncake 64blk MT):", [s.name for s in UB_V3_SPECS])
        return 0
    if not shutil.which("numactl"):
        p.error("numactl is required")
    try:
        cpus8 = select_node3_cpus(8 if "ub" in a.suite else 1)
    except ValueError as exc:
        p.error(str(exc))
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann-9.3.0.P257", "/usr/local/Ascend/cann/latest"]
    cann = next((Path(x) for x in roots if x and (Path(x) / "include/acl/acl_rt.h").exists()
                 and (Path(x) / "lib64/libacl_rt.so").exists()), None)
    if not cann:
        p.error("source CANN set_env.sh")
    pages, info = huge_available(3)
    print("HugeTLB", info, "node3_cpus=", cpus8, flush=True)
    if pages < HUGE_PAGES:
        p.error(f"need {HUGE_PAGES} free 2 MiB pages on node 3")
    out = Path(tempfile.mkdtemp(prefix="glm53-dma-v3-", dir=Path.cwd()))
    print(f"output={out}", flush=True)
    with (out / "environment.log").open("w") as log:
        print(cann, info, "node3_cpus=", cpus8, file=log, flush=True)
        for cmd in (["git", "rev-parse", "HEAD"], ["uname", "-a"], ["g++", "--version"],
                    ["numactl", "-H"], ["npu-smi", "info"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return Runner(out, cann, suites=a.suite).start()


if __name__ == "__main__":
    raise SystemExit(main())
