"""Run the GLM-5.3 A5 single-factor transfer experiments, one child per repeat."""

import argparse
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_mem_batch_compare import IOS_PER_BLOCK, PAYLOAD_PER_BLOCK, parse_cpulist, parse_numa_summary
from run_glm53_scatter import HERE, save

SUITES = ("shared", "memory", "grid", "order", "hal", "tile")
BACKENDS = ("4k-pin", "4k-map", "4k-both", "2m-pin", "2m-map", "2m-both", "fabric")
DIMS = (4, 8, 16, 32, 48)
FIELDS = ("round", "wall_ms", "submit_ms", "wait_ms", "cpu_ms", "sort_ms", "bytes", "ios",
          "h2d", "launch", "upload", "sync", "wqe_convert", "sq_send", "queues", "poll", "cpu")


@dataclass(frozen=True)
class Case:
    engine: str
    mem: str = "anon"
    mode: str = "whole"
    streams: int = 4
    dim: int = 0
    ordered: int = 0
    tile: int = 0
    buffers: int = 0

    @property
    def name(self):
        return "-".join(map(str, asdict(self).values()))

    @property
    def binary(self):
        if self.engine == "direct":
            return f"direct-{self.tile}-{self.buffers}"
        return self.engine if self.engine in ("hal", "david") else "dma"


def direct(mem="anon", mode="whole", streams=4, dim=32, ordered=0, tile=32, buffers=1):
    return Case("direct", mem, mode, streams, dim, ordered, tile, buffers)


def matrix(suites):
    cases = []
    if "shared" in suites:
        for mem in BACKENDS:
            cases.append(Case("native", mem))
            if not mem.endswith("-pin"):
                cases.append(direct(mem))
            cases.extend(Case(engine, mem, streams=0) for engine in ("hal", "david"))
        cases.append(Case("native", "malloc"))
    if "memory" in suites:
        for mem in ("anon", "memfd", "huge", "malloc", "memfd-pin", "huge-pin", "vmm"):
            cases.extend([Case("packed", mem), Case("native", mem)])
            if not mem.endswith("-pin"):
                cases.append(direct(mem))
    if "grid" in suites:
        for mode in ("whole", "layer"):
            cases.append(Case("native", mode=mode))
            cases.extend(direct(mode=mode, streams=s, dim=d) for s in (1, 4) for d in DIMS)
    if "order" in suites:
        for mode in ("whole", "layer"):
            for ordered in (0, 1):
                cases.extend([Case("native", mode=mode, ordered=ordered),
                              direct(mode=mode, ordered=ordered)])
    if "hal" in suites:
        for mem in ("anon", "malloc", "memfd-pin", "memfd", "huge"):
            cases.extend([Case("native", mem), Case("hal", mem, streams=0)])
    if "tile" in suites:
        cases.extend(direct(tile=t, buffers=b) for t in (32, 64) for b in (1, 2))
    return list(dict.fromkeys(cases))


def execute(cmd, log, timeout, env=None):
    with log.open("w") as f:
        print(shlex.join(cmd), file=f, flush=True)
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    text = log.read_text(errors="replace")
    if p.returncode:
        raise RuntimeError(f"rc={p.returncode} {text.strip().splitlines()[-1][-240:]}")
    return text


def build(case, out, cann, peer=False):
    exe = out / (("peer-" if peer else "") + case.binary)
    args = ["g++", "-std=c++17", "-O3", "-D_GNU_SOURCE"]
    if peer:
        args.append("-DSWEEP_PEER")
    if case.engine == "direct":
        args[0] = "bisheng"
        args += ["--npu-arch=dav-3510", "-DSWEEP_KERNEL", f"-DGLM53_TILE_KIB={case.tile}"]
        if case.buffers == 2:
            args.append("-DGLM53_DOUBLE_BUFFER")
        args.append(str(HERE / "glm53_direct_h2d.asc"))
    if case.engine == "hal":
        args += ["-DSWEEP_HAL", str(HERE / "third_party/mooncake/ubdma_copy.cpp")]
    if case.engine == "david":
        args += ["-DSWEEP_DAVID", str(HERE / "third_party/memfabric/hybm_stream.cpp")]
    args += [str(HERE / "glm53_sweep.cc"), f"-I{cann}/include", f"-L{cann}/lib64",
             "-lacl_rt", "-ldl", "-pthread", "-o", str(exe)]
    execute(args, out / f"build-{exe.name}.log", 300)
    return exe


def parse(case, text, blocks, rounds, cpu, david_queues=1):
    lines = text.splitlines()
    if f"verified={case.engine}" not in lines:
        raise ValueError("missing verification")
    rows = []
    syncs = case.streams * (78 if case.mode == "layer" else 1)
    launches = syncs if case.engine == "direct" else 0
    copies = {"packed": blocks, "native": blocks * IOS_PER_BLOCK, "d2d": blocks * IOS_PER_BLOCK}.get(case.engine, 0)
    for line in lines:
        if not line.startswith("sample="):
            continue
        fields = line[7:].split(",")
        if len(fields) != len(FIELDS):
            raise ValueError(line)
        vals = [int(fields[0]), *map(float, fields[1:6]), *map(int, fields[6:])]
        conv, sends, queues, polls = vals[12:16]
        if case.engine == "david":
            # For >1 block, different planes cannot be adjacent for consecutive
            # tensors of the same block. Every original segment needs one SQE.
            if ("david_sdma=1 " not in text or "sqe_type=11" not in text or
                    conv or queues != david_queues or polls < 1 or
                    sends != (blocks * IOS_PER_BLOCK if blocks > 1 else 1)):
                raise ValueError(f"David path not confirmed: {line}")
        elif case.engine == "hal":
            if min(conv, sends, queues, polls) <= 0:
                raise ValueError(f"UB DMA path not confirmed: {line}")
        elif any(vals[12:16]):
            raise ValueError(f"unexpected HAL counters: {line}")
        expected = [blocks * PAYLOAD_PER_BLOCK, blocks * IOS_PER_BLOCK, copies, launches, launches, syncs]
        if (vals[0] != len(rows) or vals[-1] != cpu or vals[6:12] != expected or
                any(v < 0 or not math.isfinite(v) for v in vals[1:6]) or vals[1] <= 0 or
                abs(vals[1] - vals[2] - vals[3]) > 1e-5):
            raise ValueError(f"counts or timing inconsistent: {line}")
        rows.append(dict(zip(FIELDS, vals)))
    if len(rows) != rounds:
        raise ValueError(f"got {len(rows)} rounds, expected {rounds}")
    return rows


def summarize(rows):
    walls = sorted(r["wall_ms"] for r in rows)
    result = {"GBps": sum(r["bytes"] for r in rows) / sum(walls) / 1e6,
              "wall_p95_ms": walls[math.ceil(0.95 * len(walls)) - 1]}
    for key in FIELDS[1:6]:
        result[key[:-3] + "_p50_ms"] = statistics.median(r[key] for r in rows)
    for key in FIELDS[6:16]:
        result[key] = statistics.mean(r[key] for r in rows)
    return result


def report(out, cases, summary, repeats, probes=()):
    means, lines = [], ["# GLM-5.3 · A5 H2D", "",
        "512 blocks，78 层，61,440 个 Tensor。每组预热 5 轮，正式 20 轮 × 3 次。",
        "带宽按有效字节和总墙钟时间计算。各项时间单位为 ms，取每次重复的分位数再平均。",
        "hal 为 Mooncake UB DMA，david 为 MemFabric David SDMA。两者使用内部队列。仅收录全部重复校验通过的方案。",
        "", "| 路径 | 内存 | 模式 | 流×维度 | 排序 | 分片KiB×缓冲 | GB/s | P50 | P95 | 提交 | 等待 | CPU |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in cases:
        data = [r for r in summary if r["case"] == c.name]
        if len(data) != repeats:
            continue
        values = {k: statistics.mean(r[k] for r in data) for k in data[0]
                  if k not in ("case", "repeat", "numa_maps", "setup_ms")}
        values["GBps"] = repeats / sum(1 / r["GBps"] for r in data)
        means.append(dict(case=c.name, **asdict(c), **values))
        keys = ("GBps", "wall_p50_ms", "wall_p95_ms", "submit_p50_ms", "wait_p50_ms", "cpu_p50_ms")
        concurrency = f"{c.streams}×{c.dim}" if c.dim else str(c.streams or "内部队列")
        tile = f"{c.tile}×{c.buffers}" if c.tile else "–"
        order = "内置" if c.engine == "hal" else ("升序" if c.ordered else "原序")
        lines.append(f"| {c.engine} | {c.mem} | {c.mode} | {concurrency} | {order} | {tile} | "
                     + " | ".join(f"{values[k]:.3f}" for k in keys) + " |")
    if means:
        save(out / "means.csv", means)
    if probes:
        def speed(mem, engine):
            return next((f"{r['GBps']:.2f}" for r in means
                         if r["mem"] == mem and r["engine"] == engine), "未完成")

        lines += ["", "## 共享内存对照（GB/s）", "",
                  "IPC 与直接读写独立验证。两项均通过才列为内存候选。带宽进程单独分配同类内存。",
                  "", "|内存|IPC|O_DIRECT|候选|Native|Ascend C|UB DMA|David SDMA|",
                  "|---|---|---|---|---:|---:|---:|---:|"]
        for mem in BACKENDS:
            checks = [next(r["status"] for r in probes if r["mem"] == mem and r["test"] == t)
                      for t in ("ipc", "odirect")]
            eligible = "是" if checks == ["ok", "ok"] else "否"
            values = [speed(mem, e) for e in ("native", "direct", "hal", "david")]
            if mem.endswith("-pin"):
                values[1] = "不测试"
            lines.append("|" + "|".join([mem, *checks, eligible, *values]) + "|")
        lines += ["", "## 硬件队列每轮计数", "",
                  "|内存|引擎|Tensor|WQE转换|SQ提交|队列|轮询/查询|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in means:
            if r["engine"] in ("hal", "david"):
                counts = [f"{r[k]:.1f}" for k in ("ios", "wqe_convert", "sq_send", "queues", "poll")]
                lines.append("|" + "|".join([r["mem"], r["engine"], *counts]) + "|")
    for mode in ("whole", "layer"):
        grid = [r for r in means if r["engine"] == "direct" and r["mode"] == mode and
                r["mem"] == "anon" and r["ordered"] == 0 and r["tile"] == 32 and r["buffers"] == 1]
        if len(grid) == 2 * len(DIMS):
            peak = max(r["GBps"] for r in grid)
            pick = min((r for r in grid if r["GBps"] >= peak * .95),
                       key=lambda r: (r["streams"] * r["dim"], r["streams"]))
            lines += ["", f"{mode} 峰值 {peak:.3f} GB/s。达到峰值 95% 的最小 streams × blockDim "
                      f"为 {pick['streams']} × {pick['dim']}（{pick['GBps']:.3f} GB/s）。"]
    lines += ["", f"完成 {len(means)}/{len(cases)} 组。失败原因见 status.csv。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def host_checks(out, cann, args):
    exe = out / "host-probe"
    results = []
    errors = (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired)
    try:
        execute(["g++", "-std=c++17", "-O2", "-D_GNU_SOURCE", str(HERE / "glm53_host_probe.cc"),
                 f"-I{cann}/include", f"-L{cann}/lib64", "-lacl_rt", "-ldl", "-pthread",
                 "-o", str(exe)], out / "build-host.log", 300)
        error = ""
    except errors as exc:
        error = str(exc)
    for mem in BACKENDS:
        for test in ("ipc", "odirect"):
            log = out / f"check-{mem}-{test}.log"
            item = dict(mem=mem, test=test, status="ok", log=log.name, error="")
            try:
                if error:
                    item["log"] = "build-host.log"
                    raise RuntimeError(error)
                text = execute(["numactl", f"--physcpubind={args.cpu}", f"--membind={args.numa_node}",
                                str(exe), str(args.device), str(args.numa_node), mem, test,
                                str(args.io_dir.resolve())], log, 100)
                if f"verified={test}" not in text.splitlines():
                    raise ValueError("no verification")
            except errors as exc:
                item.update(status="failed", error=str(exc))
            print(mem, test, item["status"], item["error"], flush=True)
            results.append(item)
            save(out / "host_checks.csv", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", nargs="+", choices=SUITES, default=["shared"])
    p.add_argument("--io-dir", type=Path, default=Path.cwd(), help="existing directory on UCM's POSIX filesystem")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--numa-node", type=int, default=3)
    p.add_argument("--cpu", type=int, default=288)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    cases = matrix(args.suite)
    print(f"unique cases={len(cases)}")
    if args.dry_run:
        if "shared" in args.suite:
            print("host checks=14 (7 IPC + 7 O_DIRECT)")
        print("\n".join(c.name for c in cases))
        return
    node, cpu = args.numa_node, args.cpu
    cpus = Path(f"/sys/devices/system/node/node{node}/cpulist")
    if (not shutil.which("numactl") or not cpus.is_file() or cpu not in parse_cpulist(cpus.read_text())
            or cpu not in os.sched_getaffinity(0)):
        p.error("check numactl and CPU/node affinity")
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann/latest", "/usr/local/Ascend/ascend-toolkit/latest"]
    cann = next((Path(x) for x in roots if x and (Path(x) / "include/acl/acl_rt.h").exists()
                 and (Path(x) / "lib64/libacl_rt.so").exists()), None)
    if not cann:
        p.error("source the CANN toolkit set_env.sh first")
    out = Path(tempfile.mkdtemp(prefix="glm53-sweep-", dir=Path.cwd()))
    print(f"output={out}", flush=True)
    save(out / "cases.csv", [dict(case=c.name, **asdict(c)) for c in cases])
    with (out / "environment.log").open("w") as f:
        print(args, cann, file=f, flush=True)
        for cmd in (["git", "rev-parse", "HEAD"], ["uname", "-a"], ["g++", "--version"],
                    ["findmnt", "-T", str(args.io_dir.resolve()), "-o", "TARGET,SOURCE,FSTYPE"],
                    ["getconf", "PAGESIZE"],
                    ["bisheng", "--version"], ["numactl", "-H"], ["npu-smi", "info", "-t", "topo"]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, timeout=15)
                except subprocess.TimeoutExpired:
                    print("timeout", cmd, file=f)
        for path in Path(f"/sys/devices/system/node/node{node}/hugepages").glob("*/*hugepages"):
            print(path, path.read_text().strip(), file=f)
    probes = host_checks(out, cann, args) if "shared" in args.suite else []
    binaries, statuses, summary, raw = {}, [], [], []
    blocked = set()
    errors = (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired)
    for c in cases:
        if c.binary not in binaries:
            try:
                binaries[c.binary] = build(c, out, cann)
            except errors as exc:
                binaries[c.binary] = None
                print("build failed", c.binary, exc, flush=True)
    for rep in ([-1] if args.smoke_only else [-1, 0, 1, 2]):
        smoke = rep == -1
        sequence = cases.copy()
        if not smoke:
            random.Random(53 + rep).shuffle(sequence)
        for c in sequence:
            if c in blocked:
                continue
            # Align even a one-Tensor layer's per-stream address upload to 64 B.
            small = 1 if c.engine == "hal" else (32 if c.mode == "layer" else 4)
            blocks, warm, rounds = (small, 0, 1) if smoke else (512, 5, 20)
            log = out / f"{c.name}-{'smoke' if smoke else rep}.log"
            status = dict(case=c.name, repeat=rep, status="ok", log=log.name, error="")
            try:
                if binaries[c.binary] is None:
                    status["log"] = f"build-{c.binary}.log"
                    raise RuntimeError("build failed")
                argv = [args.device, node, blocks, warm, rounds, max(rep, 0), c.engine, c.mem,
                        c.mode, c.streams, c.dim, c.ordered]
                cmd = ["numactl", f"--physcpubind={cpu}", f"--membind={node}", str(binaries[c.binary])]
                text = execute(cmd + list(map(str, argv)), log, 180)
                data = parse(c, text, blocks, rounds, cpu)
                if not smoke:
                    stats = summarize(data)
                    setup = next((s[9:] for s in text.splitlines() if s.startswith("setup_ms=")), "")
                    summary.append(dict(case=c.name, repeat=rep, **stats, setup_ms=setup,
                                        numa_maps=";".join(parse_numa_summary(text)["numa_maps"])))
                    raw.extend(dict(case=c.name, repeat=rep, **r) for r in data)
                    save(out / "rounds.csv", raw)
                    save(out / "summary.csv", summary)
                    print(rep, c.name, f"{stats['GBps']:.3f} GB/s", flush=True)
            except errors as exc:
                status.update(status="failed", error=str(exc))
                blocked.add(c)
                print("FAILED", rep, c.name, exc, flush=True)
            statuses.append(status)
            save(out / "status.csv", statuses)
        if not smoke:
            report(out, cases, summary, 3, probes)
    print(f"verified={len(cases)-len(blocked)}/{len(cases)} output={out}", flush=True)
    if blocked or any(r["status"] != "ok" for r in probes):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
