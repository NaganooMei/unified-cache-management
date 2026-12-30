# SPDX-License-Identifier: Apache-2.0
"""Suzhou 22 follow-up. Independent subprocesses, no ACL fallback or host reconfiguration."""
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_sweep import Case, HERE, build, direct, execute, parse, parse_cpulist, save, summarize

PLANS = ("layer", "ipc", "pages", "queues")
LAYERS = [Case("native", "4k-pin", "layer"), Case("native", "4k-map", "layer"), direct("4k-map", "layer")]
SIZES = {"david": (4, 16, 17, 18, 512), "hal": (1, 4, 8, 16, 32, 64, 512)}
ERRORS = (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired)
HUGE_PAGES = 512 * 6905856 // (2 << 20)


@dataclass(frozen=True)
class Trial:
    case: Case
    peer: int = -1
    test: str = ""
    window: bool = False
    pages: bool = False

    @property
    def name(self):
        if self.peer >= 0:
            return f"ipc-{self.case.mem}-dev{self.peer}-{self.test}"
        return ("pages-" if self.pages else "") + self.case.name + ("-window" if self.window else "")


def huge_available(node, root=Path("/")):
    node_path = root / f"sys/devices/system/node/node{node}/hugepages/hugepages-2048kB/free_hugepages"
    system = root / "sys/kernel/mm/hugepages/hugepages-2048kB"
    info = {}
    if not node_path.exists():
        return 0, "node HugeTLB free count unavailable"
    info["node_free"] = int(node_path.read_text())
    limits = [info["node_free"]]
    if (system / "resv_hugepages").exists() and (system / "free_hugepages").exists():
        info["system_unreserved"] = int((system / "free_hugepages").read_text()) - int(
            (system / "resv_hugepages").read_text()
        )
        limits.append(info["system_unreserved"])
    cg = root / "sys/fs/cgroup"
    for base, limit, used in [(cg, "max", "current"), (cg / "hugetlb", "limit_in_bytes", "usage_in_bytes")]:
        for prefix in ("hugetlb.2MB.", "hugetlb.2MB.rsvd."):
            if (base / (prefix + limit)).exists():
                value = (base / (prefix + limit)).read_text().strip()
                info[prefix + limit] = value
                if value != "max":
                    current = int((base / (prefix + used)).read_text())
                    info[prefix + used] = current
                    limits.append((int(value) - current) // (2 << 20))
    return min(limits), str(info)


def layer_rows(text, rows):
    result = []
    for line in text.splitlines():
        if not line.startswith("layer_ms="):
            continue
        r, l, n, ms = line[9:].split(",")
        i, j = divmod(len(result), 78)
        count = 3 if j < 2 or (j - 2) % 4 == 0 else 1
        if (int(r), int(l), int(n)) != (i, j, count) or not 0 < float(ms) < math.inf:
            raise ValueError("bad layer record " + line)
        result.append(dict(round=i, layer=j, ios_per_block=count, wall_ms=float(ms)))
    if len(result) != 78 * len(rows):
        raise ValueError("missing layer records")
    for i, row in enumerate(rows):
        elapsed = sum(t["wall_ms"] for t in result[78 * i : 78 * (i + 1)])
        if abs(elapsed - row["wall_ms"]) > max(0.05, row["wall_ms"] * 0.01):
            raise ValueError("layer times disagree with round")
    return result


def peer_verified(text, test):
    lines = text.splitlines()
    required = [
        "peer_device_addr_ready=1",
        "release_done owner=0",
        "release_done owner=1",
        f"verified_peer={test}",
    ]
    if test in ("write", "chain"):
        required.append("owner_dump_verified=0")
    if test == "chain":
        required.append("owner_dump_verified=1")
        if lines.count("owner_dpc_verified=1") != 4 or lines.count("verified=direct") != 2:
            raise ValueError("incomplete DPC round trips")
    if not all(x in lines for x in required):
        raise ValueError("peer verification missing")


def probe_sizes(engine, run):
    """Bracket the first observed failure. Layout changes can make failures non-monotonic."""
    results = {size: run(size) for size in SIZES[engine]}
    if engine == "hal":
        for lo, hi in zip(SIZES[engine], SIZES[engine][1:]):
            if results[lo] and not results[hi]:
                while hi - lo > 1:
                    mid = (hi + lo) // 2
                    results[mid] = run(mid)
                    if results[mid]:
                        lo = mid
                    else:
                        hi = mid
                break
    return all(results.values())


def mounted_dtfs(path):
    if not path.is_dir() or not os.access(path, os.W_OK):
        return False
    try:
        fs = subprocess.check_output(
            ["findmnt", "-n", "-T", str(path.resolve()), "-o", "FSTYPE"], text=True, timeout=10
        ).strip()
        return fs == "dtfs"
    except (OSError, subprocess.SubprocessError):
        return False


class Runner:
    def __init__(self, args, cann, out):
        self.a, self.cann, self.out = args, cann, out
        self.status, self.summary, self.raw, self.layers = [], [], [], []
        self.binaries = {}
        self.dpc = mounted_dtfs(args.io_dir)

    def mark(self, name, status, reason="", log="", blocks=0, repeat=-1, phase="resource"):
        self.status.append(
            dict(case=name, phase=phase, blocks=blocks, repeat=repeat, status=status, log=log, reason=reason)
        )
        save(self.out / "status.csv", self.status)
        print(name, phase, blocks, repeat, status, reason, flush=True)
        return status == "ok"

    def run(self, t, blocks, rep=-1):
        c, a = t.case, self.a
        hw = c.engine in SIZES
        formal = rep >= 0
        phase = "formal" if formal else ("diagnostic" if hw else "probe")
        warm, rounds = (5, 20) if formal else (0, 2 if hw else 1)
        log = self.out / f"{t.name}-{blocks}-{rep}.log"
        binary = ("peer-" if t.peer >= 0 else "") + c.binary
        try:
            if binary not in self.binaries:
                self.binaries[binary] = None
                try:
                    self.binaries[binary] = build(c, self.out, self.cann, t.peer >= 0)
                except ERRORS as exc:
                    print(binary, "compile", exc, flush=True)
            exe = self.binaries[binary]
            if exe is None:
                log = self.out / f"build-{binary}.log"
                raise RuntimeError("compile failed")
            cmd = ["numactl", f"--physcpubind={a.cpu}", f"--membind={a.numa_node}", str(exe)]
            if t.peer >= 0:
                argv = [a.device, t.peer, a.numa_node, c.mem, t.test, blocks, max(rep, 0), a.io_dir.resolve()]
            else:
                argv = [
                    a.device,
                    a.numa_node,
                    blocks,
                    warm,
                    rounds,
                    max(rep, 0),
                    c.engine,
                    c.mem,
                    c.mode,
                    c.streams,
                    c.dim,
                    c.ordered,
                ]
            env = {k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}
            if hw:
                env["GLM53_STRICT"] = "1"
                if not formal:
                    env["GLM53_TRACE"] = "1"
                if t.window:
                    env["GLM53_WINDOW"] = "1"
            text = execute(cmd + list(map(str, argv)), log, 260, env)
            if t.peer >= 0:
                peer_verified(text, t.test)
            if hw and f"window={int(t.window)} strict=1 trace={int(not formal)}" not in text:
                raise ValueError("wrong queue settings")
            if t.test not in ("write", "chain"):
                if t.peer >= 0 and blocks == 1:
                    c = direct(c.mem, streams=1) if c.engine == "direct" else Case("d2d", c.mem, streams=1)
                rows = parse(c, text, blocks, rounds, a.cpu)
                details = layer_rows(text, rows) if c.mode == "layer" else []
                if formal:
                    if c.engine == "d2d":
                        for row in rows:
                            row["d2d"], row["h2d"] = row["h2d"], 0
                    stats = summarize(rows)
                    stats["d2d"] = rows[0].get("d2d", 0)
                    key = dict(case=t.name, repeat=rep)
                    self.summary.append(dict(**key, **stats))
                    self.raw.extend(dict(**key, **{"d2d": 0, **row}) for row in rows)
                    self.layers.extend(dict(**key, **row) for row in details)
                    self.report()
        except ERRORS as exc:
            return self.mark(t.name, "failed", str(exc), log.name, blocks, rep, phase)
        return self.mark(t.name, "ok", "", log.name, blocks, rep, phase)

    def ipc(self, memories, peers):
        formal = []
        for mem in memories:
            for dev in peers:
                passed = {}
                for test in ("d2d", "write", "direct", "chain"):
                    case = direct(mem) if test in ("direct", "chain") else Case("d2d", mem)
                    t = Trial(case, dev, test)
                    if test == "chain" and not self.dpc:
                        self.mark(t.name, "skipped", "writable dtfs directory unavailable")
                        continue
                    if test == "chain" and not (passed["write"] and passed["direct"]):
                        self.mark(t.name, "skipped", "requires device write and kernel read")
                        continue
                    passed[test] = self.run(t, 1)
                    if passed[test] and test == "write":
                        self.run(t, 512)
                    if passed[test] and test in ("d2d", "direct"):
                        formal.append(t)
        return formal

    def page_checks(self):
        exe = self.out / "host-probe"
        try:
            execute(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-D_GNU_SOURCE",
                    str(HERE / "glm53_host_probe.cc"),
                    f"-I{self.cann}/include",
                    f"-L{self.cann}/lib64",
                    "-lacl_rt",
                    "-ldl",
                    "-pthread",
                    "-o",
                    str(exe),
                ],
                self.out / "build-host.log",
                300,
            )
        except ERRORS as exc:
            self.mark("page-checks", "failed", str(exc), "build-host.log")
            return
        for mem in ("4k-map", "2m-map"):
            for test in ("ipc", "odirect"):
                name = f"pages-{mem}-{test}"
                if test == "odirect" and not self.dpc:
                    self.mark(name, "skipped", "writable dtfs directory unavailable")
                    continue
                log = self.out / (name + ".log")
                try:
                    text = execute(
                        [
                            "numactl",
                            f"--physcpubind={self.a.cpu}",
                            f"--membind={self.a.numa_node}",
                            str(exe),
                            str(self.a.device),
                            str(self.a.numa_node),
                            mem,
                            test,
                            str(self.a.io_dir.resolve()),
                        ],
                        log,
                        100,
                    )
                    if f"verified={test}" not in text.splitlines():
                        raise ValueError("missing host verification")
                    self.mark(name, "ok", log=log.name, blocks=1, phase="probe")
                except ERRORS as exc:
                    self.mark(name, "failed", str(exc), log.name, 1, phase="probe")

    def queues(self):
        passed = []
        for engine in SIZES:
            c = Case(engine, "4k-map", streams=0)
            if probe_sizes(engine, lambda n: self.run(Trial(c), n)):
                passed.append(Trial(c))
            limited = Trial(c, window=True)
            if self.run(limited, 18) and self.run(limited, 512):
                passed.append(limited)
        return passed

    def formal(self, trials):
        active = list(trials)
        for rep in range(3):
            random.Random(53 + rep).shuffle(active)
            for t in active.copy():
                if not self.run(t, 512, rep):
                    active.remove(t)

    def report(self):
        lines = [
            "# GLM-5.3 · A5 复测",
            "",
            "仅列 512 块、3 次完整重复。时间单位 ms。"
            "IPC 测量 Peer 读取，不含导入及 DPC。队列分窗内部等待计入提交。",
            "",
            "|方案|GB/s|P50|P95|提交|等待|CPU|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        means = []
        for name in sorted({r["case"] for r in self.summary}):
            rows = [r for r in self.summary if r["case"] == name]
            if sorted(r["repeat"] for r in rows) != [0, 1, 2]:
                continue
            m = {k: statistics.mean(r[k] for r in rows) for k in rows[0] if k not in ("case", "repeat")}
            m["GBps"] = statistics.harmonic_mean(r["GBps"] for r in rows)
            means.append(dict(case=name, **m))
            cols = ("GBps", "wall_p50_ms", "wall_p95_ms", "submit_p50_ms", "wait_p50_ms", "cpu_p50_ms")
            lines.append(f"|{name}|" + "|".join(f"{m[k]:.3f}" for k in cols) + "|")
        if self.layers:
            lines += ["", "|逐层方案|每块 IO 数|层耗时 P50|P95|", "|---|---:|---:|---:|"]
            for m in means:
                for n in (1, 3):
                    vals = sorted(
                        r["wall_ms"]
                        for r in self.layers
                        if r["case"] == m["case"] and r["ios_per_block"] == n
                    )
                    if vals:
                        lines.append(
                            f"|{m['case']}|{n}|{statistics.median(vals):.4f}|"
                            f"{vals[math.ceil(.95*len(vals))-1]:.4f}|"
                        )
        for file, rows in [
            ("means", means),
            ("summary", self.summary),
            ("rounds", self.raw),
            ("layers", self.layers),
        ]:
            if rows:
                save(self.out / (file + ".csv"), rows)
        lines += [
            "",
            "## 功能验证、诊断与未完成项",
            "",
            "|组别|阶段|块数|结果|日志或说明|",
            "|---|---|---:|---|---|",
        ]
        for r in self.status:
            if r["phase"] != "formal" or r["status"] != "ok":
                lines.append(
                    f"|{r['case']}|{r['phase']}|{r['blocks']}|{r['status']}|" f"{r['log'] or r['reason']}|"
                )
        (self.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def start(self):
        a = self.a
        if "layer" in a.suite:
            self.formal([Trial(c) for c in LAYERS if self.run(Trial(c), 32)])
        if "ipc" in a.suite:
            peers = [a.device]
            if a.peer_device is None:
                self.mark("cross-device", "skipped", "no --peer-device")
            else:
                peers.append(a.peer_device)
            trials = self.ipc(["4k-map", "fabric", "local"], peers)
            for mem in ("4k-map", "fabric"):
                t = Trial(direct(mem))
                if self.run(t, 4):
                    trials.append(t)
            self.formal(trials)
        if "pages" in a.suite:
            try:
                free, reason = huge_available(a.numa_node)
            except ERRORS as exc:
                free, reason = 0, str(exc)
            self.mark(
                "HugeTLB",
                "ok" if free >= HUGE_PAGES else "skipped",
                f"need {HUGE_PAGES} pages, available {free}, {reason}",
            )
            if free >= 4:
                self.page_checks()
            if free >= HUGE_PAGES:
                cases = [
                    Trial(c, pages=True) for m in ("4k-map", "2m-map") for c in (Case("native", m), direct(m))
                ]
                self.formal([t for t in cases if self.run(t, 4)])
        if "queues" in a.suite:
            self.formal(self.queues())
        self.report()
        print(
            "failed",
            sum(r["status"] == "failed" for r in self.status),
            "skipped",
            sum(r["status"] == "skipped" for r in self.status),
        )
        return (
            2
            if any(r["status"] == "failed" for r in self.status)
            else (3 if any(r["status"] == "skipped" for r in self.status) else 0)
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", nargs="+", choices=PLANS, default=PLANS)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--peer-device", type=int)
    p.add_argument("--numa-node", type=int, default=3)
    p.add_argument("--cpu", type=int, default=288)
    p.add_argument("--io-dir", type=Path, default=Path("/mnt/fs_ucm"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.peer_device is not None and (a.peer_device < 0 or a.peer_device == a.device):
        p.error("--peer-device must be another visible NPU")
    print(a)
    if a.dry_run:
        for suite in a.suite:
            print(
                suite,
                {
                    "layer": [c.name for c in LAYERS],
                    "ipc": "4k-map/fabric/local d2d/write/direct/chain",
                    "pages": f"4k-map vs 2m-map if >= {HUGE_PAGES} pages",
                    "queues": SIZES,
                }[suite],
            )
        return 0
    cpus = Path(f"/sys/devices/system/node/node{a.numa_node}/cpulist")
    if (
        not shutil.which("numactl")
        or not cpus.is_file()
        or a.cpu not in parse_cpulist(cpus.read_text())
        or a.cpu not in os.sched_getaffinity(0)
    ):
        p.error("check numactl and CPU/node affinity")
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann/latest", "/usr/local/Ascend/ascend-toolkit/latest"]
    cann = next(
        (
            Path(x)
            for x in roots
            if x and (Path(x) / "include/acl/acl_rt.h").exists() and (Path(x) / "lib64/libacl_rt.so").exists()
        ),
        None,
    )
    if not cann:
        p.error("source CANN set_env.sh")
    out = Path(tempfile.mkdtemp(prefix="glm53-followup-", dir=Path.cwd()))
    print(f"output={out}", flush=True)
    with (out / "environment.log").open("w") as log:
        print(a, cann, file=log, flush=True)
        for cmd in (
            ["git", "rev-parse", "HEAD"],
            ["uname", "-a"],
            ["numactl", "-H"],
            ["findmnt", "-T", str(a.io_dir.resolve())],
            ["mount", "-t", "dtfs"],
            ["npu-smi", "info", "-t", "topo"],
            ["bisheng", "--version"],
            ["g++", "--version"],
        ):
            try:
                subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, timeout=20)
            except ERRORS as exc:
                print(exc, file=log)
    rc = Runner(a, cann, out).start()
    print(f"output={out} rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
