# SPDX-License-Identifier: Apache-2.0
"""Suzhou 22 A5 hardware DMA v2 experiments (Topic A: David A1/A2/A3; Topic B: Mooncake CQE + MT)."""
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_followup import ERRORS, HUGE_PAGES, huge_available
from run_glm53_sweep import Case, build, execute, parse, parse_cpulist, save, summarize

IOS = 512 * 120
TIMES = ("convert_ms", "send_ms", "capacity_ms", "inner_ms")
COUNTS = ("descriptors", "send_calls", "drains", "reports")


@dataclass(frozen=True)
class DavidSpec:
    name: str
    batch: int
    retry: bool
    head_update: int
    rt_sq: bool


@dataclass(frozen=True)
class UbSpec:
    name: str
    window: int
    threads: int
    cqe: bool


DAVID_ABLATION = (
    DavidSpec("david-a1-hal-retry-b64", batch=64, retry=True, head_update=0, rt_sq=False),
    DavidSpec("david-a2-hal-head64-b64", batch=64, retry=True, head_update=64, rt_sq=False),
    DavidSpec("david-a3-rt-head64-b64", batch=64, retry=True, head_update=64, rt_sq=True),
)

UB_SPECS = (
    UbSpec("ub-b1-61440-cqe-t1", window=IOS, threads=1, cqe=True),
    UbSpec("ub-b2-61440-cqe-t4", window=IOS, threads=4, cqe=True),
    UbSpec("ub-b3-61440-cqe-t8", window=IOS, threads=8, cqe=True),
)


def select_node3_cpus(count, base_cpu=288, allowed=None, node_cpus=None):
    if allowed is None:
        allowed = set(os.sched_getaffinity(0))
    if node_cpus is None:
        node_cpus = parse_cpulist(Path("/sys/devices/system/node/node3/cpulist").read_text())
    usable = sorted(c for c in node_cpus if c in allowed)
    if base_cpu not in usable:
        raise ValueError(f"base CPU {base_cpu} not in allowed node 3 CPUs")
    tail = [c for c in usable if c >= base_cpu]
    head = [c for c in usable if c < base_cpu]
    ordered = tail + head
    if len(ordered) < count:
        raise ValueError(f"need {count} node 3 CPUs, only {len(ordered)} available")
    return ordered[:count]


def decode_david(case, text, spec, rounds):
    rows = parse(case, text, 512, rounds, 288)
    extra = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("queue_sample=")]
    retry_lines = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("david_retries=")]
    if len(extra) != rounds or len(retry_lines) != rounds:
        raise ValueError("missing David queue_sample or david_retries lines")
    min_calls = IOS // spec.batch
    # Runtime SQ depth (e.g. 2049) is not a multiple of 64/256, so wrap-boundary flushes add <= ~35 sends.
    max_calls = min_calls if not spec.rt_sq else (min_calls + IOS // 1024 + 16)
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
                row["drains"] != IOS // 1024 or row["reports"] != row["drains"]):
            raise ValueError(
                f"David count mismatch desc={row['descriptors']} calls={row['send_calls']} "
                f"drains={row['drains']} reports={row['reports']}"
            )
        row["sq_send"] = row["send_calls"]
    return rows


def decode_ub(case, text, spec, rounds):
    rows = parse(case, text, 512, rounds, 288)
    extra = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("queue_sample=")]
    if len(extra) != rounds:
        raise ValueError("missing UB queue_sample lines")
    expected_drains = IOS // spec.window
    for i, (row, fields) in enumerate(zip(rows, extra)):
        if len(fields) != 9 or int(fields[0]) != i:
            raise ValueError("bad UB queue sample")
        row.update(zip(TIMES, map(float, fields[1:5])))
        row.update(zip(COUNTS, map(int, fields[5:])))
        row["retries"] = 0
        row["other_ms"] = row["submit_ms"] - sum(row[k] for k in TIMES)
        if any(not math.isfinite(row[k]) or row[k] < -1e-3 for k in TIMES + ("other_ms",)):
            raise ValueError("overlapping UB timers")
        if (row["drains"] != expected_drains or row["send_calls"] != row["sq_send"] or
                row["descriptors"] <= 0):
            raise ValueError("UB DMA window or WQE count mismatch")
        if spec.cqe and row["reports"] < row["send_calls"]:
            raise ValueError(f"UB CQE reports ({row['reports']}) < doorbells ({row['send_calls']})")
    return rows


def stats(rows):
    data = summarize(rows)
    for key in TIMES + ("other_ms",):
        data[key[:-3] + "_p50_ms"] = statistics.median(r[key] for r in rows)
    for key in COUNTS + ("retries",):
        data[key] = statistics.mean(r[key] for r in rows)
    return data


def aggregate(summary):
    means = []
    for case in dict.fromkeys(r["case"] for r in summary):
        rows = [r for r in summary if r["case"] == case]
        if sorted(r["repeat"] for r in rows) == [0, 1, 2]:
            means.append(dict(case=case, **{k: statistics.mean(r[k] for r in rows)
                                            for k in rows[0] if k not in ("case", "repeat")}))
    return means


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
                f"rt_sq={int(spec.rt_sq)} retry={int(spec.retry)} head_update={spec.head_update}"
            )
            if (f"queue_probe={spec.batch}" not in text.splitlines() or "host_mem=2m-both " not in text or
                    expected_cfg not in text or f"window=1 strict=1 trace={int(rep < 0)}" not in text):
                raise ValueError("unexpected David configuration or verification settings")
            rows = decode_david(case, text, spec, rounds)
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
                raise ValueError("unexpected UB DMA configuration or verification settings")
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
            passed_specs = []
            for spec in DAVID_ABLATION:
                if self.bench_david(spec):
                    passed_specs.append(spec)
            if passed_specs:
                # Prefer A3 (rt-head64), else A2 (hal-head64), else A1 (hal-retry) for batch=256 follow-up.
                winner = passed_specs[-1]
                b256 = DavidSpec(
                    winner.name.replace("-b64", "-b256"),
                    batch=256,
                    retry=winner.retry,
                    head_update=winner.head_update,
                    rt_sq=winner.rt_sq,
                )
                self.bench_david(b256)
            else:
                self.mark("david-b256", "bandwidth", "skipped", "no David A1/A2/A3 mode passed b64")

        if "hal" in self.binaries:
            b1 = UB_SPECS[0]
            if self.bench_ub(b1):
                for spec in UB_SPECS[1:]:
                    self.bench_ub(spec)
            else:
                for spec in UB_SPECS[1:]:
                    self.mark(spec.name, "trace", "skipped", "B1 (t1 CQE) failed verification")

        means = aggregate(self.summary)
        if means:
            save(self.out / "means.csv", means)
        self.report(means)
        expected = (4 if "david" in self.suites else 0) + (3 if "ub" in self.suites else 0)
        print(f"output={self.out} complete={len(means)}/{expected} samples={len(self.raw)}")
        return 2 if any(r["status"] != "ok" for r in self.status) else 0

    def report(self, means):
        lines = [
            "# Suzhou 22 · GLM-5.3 Hardware DMA v2 (David A1/A2/A3 & Mooncake CQE + MT)",
            "2 MiB HugeTLB + PINNED | MAPPED, NPU 0, NUMA 3, main CPU 288. 512 blocks, 61,440 tensors.",
            "Means of 3 repeats (5 warmup + 20 verified rounds each). Timings in ms, median per repeat.",
            "CPU is cumulative thread CPU time across main + all worker threads.",
            "Topic A (David): wrCqe=1 per 1,024-SQE window; A1=HAL+retry, A2=HAL+retry+headUpdate(64), A3=RuntimeSQ+retry+headUpdate(64); winner also tests batch=256.",
            "Topic B (Mooncake): full 61,440 IO with strict CQE completion wait across 1 / 4 / 8 pinned NUMA-3 threads.",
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
            print("Topic A (David):", [s.name for s in DAVID_ABLATION], "+ winner b256")
        if "ub" in a.suite:
            print("Topic B (Mooncake UB DMA):", [s.name for s in UB_SPECS])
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
    out = Path(tempfile.mkdtemp(prefix="glm53-dma-v2-", dir=Path.cwd()))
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
