# SPDX-License-Identifier: Apache-2.0
"""Single-card Suzhou 22 queue experiments. Use run_suzhou22_matrix.py --queues on the host."""
import argparse
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_followup import ERRORS, HUGE_PAGES, huge_available
from run_glm53_sweep import Case, build, execute, parse, parse_cpulist, save, summarize

WINDOWS = (120, 480, 1920, 7680, 61440)
PREFIXES = (1024, 2047, 2048, 2049)
BATCHES = (1, 64, 256)
IOS = 512 * 120
TIMES = ("convert_ms", "send_ms", "capacity_ms", "inner_ms")
COUNTS = ("descriptors", "send_calls", "drains", "reports")


def check_prefix(text, prefix, cqe):
    count = 1 if prefix == 1024 else 2
    marker = f"prefix_verified={prefix} calls={prefix} drains={count} reports={count if cqe else 0}"
    if marker not in text.splitlines() or "sample=" in text:
        raise ValueError("prefix verification or CQE count mismatch")


def decode(case, text, size, cqe, rounds):
    rows = parse(case, text, 512, rounds, 288)
    extra = [line.split("=")[1].split(",") for line in text.splitlines() if line.startswith("queue_sample=")]
    if len(extra) != rounds:
        raise ValueError("missing queue samples")
    for i, (row, fields) in enumerate(zip(rows, extra)):
        if len(fields) != 9 or int(fields[0]) != i:
            raise ValueError("bad queue sample")
        row.update(zip(TIMES, map(float, fields[1:5])))
        row.update(zip(COUNTS, map(int, fields[5:])))
        row["other_ms"] = row["submit_ms"] - sum(row[k] for k in TIMES)
        if any(not math.isfinite(row[k]) or row[k] < -1e-5 for k in TIMES + ("other_ms",)):
            raise ValueError("overlapping timers")
        if case.engine == "david":
            # Legacy sample format counts logical SQEs. Export real send calls separately.
            if (row["descriptors"] != IOS or row["send_calls"] != IOS // size or
                    row["drains"] != IOS // 1024 or row["reports"] != int(cqe) * row["drains"]):
                raise ValueError("David SQE, send or CQE count mismatch")
            row["sq_send"] = row["send_calls"]
        elif (row["drains"] != IOS // size or row["send_calls"] != row["sq_send"] or
              row["descriptors"] <= 0 or row["reports"]):
            raise ValueError("UB DMA window or WQE count mismatch")
    return rows


def stats(rows):
    data = summarize(rows)
    for key in TIMES + ("other_ms",):
        data[key[:-3] + "_p50_ms"] = statistics.median(r[key] for r in rows)
    data.update({k: statistics.mean(r[k] for r in rows) for k in COUNTS})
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
    def __init__(self, out, cann):
        self.out, self.cann = out, cann
        self.binaries = {}
        self.status, self.raw, self.summary = [], [], []

    def mark(self, name, phase, status, reason="", log=""):
        print(name, phase, status, reason, flush=True)
        self.status.append(dict(case=name, phase=phase, status=status, reason=reason, log=log))
        save(self.out / "status.csv", self.status)
        return status == "ok"

    def run(self, engine, size, cqe=False, prefix=0, rep=-1):
        case = Case(engine, "2m-both", streams=0)
        name = f"ub-{size}" if engine == "hal" else f"david-{size}-cqe{int(cqe)}"
        phase = f"prefix-{prefix}" if prefix else ("trace" if rep < 0 else f"repeat-{rep}")
        log = self.out / f"{name}-{phase}.log"
        warm, rounds = (0, 1) if rep < 0 else (5, 20)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}
        env.update(GLM53_WINDOW="1", GLM53_STRICT="1", GLM53_QUEUE=str(size))
        if rep < 0:
            env["GLM53_TRACE"] = "1"
        if cqe:
            env["GLM53_CQE"] = "1"
        if prefix:
            env["GLM53_PREFIX"] = str(prefix)
        argv = ["numactl", "--physcpubind=288", "--membind=3", str(self.binaries[engine]),
                "0", "3", "512", str(warm), str(rounds), str(max(rep, 0)), engine, case.mem,
                "whole", "0", "0", "0"]
        try:
            text = execute(argv, log, 420, env)
            if (f"queue_probe={size}" not in text.splitlines() or "host_mem=2m-both " not in text or
                    f"window=1 strict=1 trace={int(rep < 0)}" not in text):
                raise ValueError("unexpected memory, queue or verification settings")
            if prefix:
                check_prefix(text, prefix, cqe)
            else:
                rows = decode(case, text, size, cqe, rounds)
                if rep >= 0:
                    meta = dict(case=name, repeat=rep)
                    self.summary.append({**meta, **stats(rows)})
                    self.raw.extend({**meta, **row} for row in rows)
                    save(self.out / "rounds.csv", self.raw)
                    save(self.out / "summary.csv", self.summary)
        except ERRORS as exc:
            return self.mark(name, phase, "failed", str(exc), log.name)
        return self.mark(name, phase, "ok", log=log.name)

    def benchmark(self, engine, size, cqe=False):
        # A trace run is diagnostic only. A failing case never contributes bandwidth.
        if self.run(engine, size, cqe):
            for rep in range(3):
                if not self.run(engine, size, cqe, rep=rep):
                    break

    def start(self):
        for engine in ("hal", "david"):
            try:
                self.binaries[engine] = build(Case(engine, "2m-both", streams=0), self.out, self.cann)
            except ERRORS as exc:
                self.mark(engine, "build", "failed", str(exc), f"build-{engine}.log")
        if "hal" in self.binaries:
            for window in WINDOWS:
                self.benchmark("hal", window)
        if "david" in self.binaries:
            passed = []
            for cqe in (False, True):
                # Each endpoint gets a fresh process. Do not short-circuit after a timeout.
                results = [self.run("david", 1, cqe, prefix) for prefix in PREFIXES]
                if all(results):
                    passed.append(cqe)
            if passed:
                # Keep one completion policy fixed across batch sizes. Prefer the original.
                for batch in BATCHES:
                    self.benchmark("david", batch, passed[0])
            else:
                self.mark("david", "bandwidth", "skipped", "no completion policy passed every boundary")
        means = aggregate(self.summary)
        if means:
            save(self.out / "means.csv", means)
        self.report(means)
        print(f"output={self.out} complete={len(means)}/8 samples={len(self.raw)}")
        return 2 if any(r["status"] != "ok" for r in self.status) else 0

    def report(self, means):
        lines = [
            "# Suzhou 22 · GLM-5.3 whole H2D",
            "2 MiB HugeTLB + PINNED | MAPPED, NPU 0, node 3, CPU 288. 512 blocks, 61,440 tensors.",
            "Means of 3 repeats (5 warmup + 20 verified rounds each). Timings in ms, median per repeat.",
            "Submit includes Convert, Send, slow capacity checks, intermediate drains and Other.",
            "Wait is the final drain. CPU is thread time. Component medians need not sum to wall time.",
            "UB suffix = IO per window. David suffix = SQEs per send, then batch-tail CQE flag.",
            "David uses 1,024 SQEs per sync window. CQE mode requires a matching completion per window.",
            "",
            "|Case|GB/s|Wall P50|P95|Submit|Convert|Send|Capacity|Inner drain|Other|Wait|CPU|Drains|Sends|",
            "|---|" + "---:|" * 13,
        ]
        keys = ("GBps", "wall_p50_ms", "wall_p95_ms", "submit_p50_ms", "convert_p50_ms",
                "send_p50_ms", "capacity_p50_ms", "inner_p50_ms", "other_p50_ms", "wait_p50_ms",
                "cpu_p50_ms", "drains", "send_calls")
        for m in means:
            lines.append(f"|{m['case']}|" + "|".join(f"{m[k]:.3f}" for k in keys) + "|")
        lines += ["", "## David boundary checks and failures", ""]
        for r in self.status:
            if r["phase"].startswith("prefix") or r["status"] != "ok":
                lines.append("- {case} {phase} {status} {reason} {log}".format(**r))
        (self.out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    if p.parse_args().dry_run:
        print("2m-both, 512 blocks. UB windows", WINDOWS)
        print("David fresh queues, CQE off/on", PREFIXES, "then gated send sizes", BATCHES)
        return 0
    if (not shutil.which("numactl") or 288 not in os.sched_getaffinity(0) or
            288 not in parse_cpulist(Path("/sys/devices/system/node/node3/cpulist").read_text())):
        p.error("check numactl and CPU/node affinity")
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann-9.3.0.P257", "/usr/local/Ascend/cann/latest"]
    cann = next((Path(x) for x in roots if x and (Path(x) / "include/acl/acl_rt.h").exists()
                 and (Path(x) / "lib64/libacl_rt.so").exists()), None)
    if not cann:
        p.error("source CANN set_env.sh")
    pages, info = huge_available(3)
    print("HugeTLB", info)
    if pages < HUGE_PAGES:
        p.error(f"need {HUGE_PAGES} free 2 MiB pages on node 3")
    out = Path(tempfile.mkdtemp(prefix="glm53-queues-", dir=Path.cwd()))
    print(f"output={out}", flush=True)
    with (out / "environment.log").open("w") as log:
        print(cann, info, file=log, flush=True)
        for cmd in (["git", "rev-parse", "HEAD"], ["uname", "-a"], ["g++", "--version"],
                    ["numactl", "-H"], ["npu-smi", "info"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return Runner(out, cann).start()


if __name__ == "__main__":
    raise SystemExit(main())
