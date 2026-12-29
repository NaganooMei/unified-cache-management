"""Build an A5 C++ executable and collect two GLM-5.3 whole-block H2D baselines."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import tempfile

from run_glm53_mem_batch_compare import (
    IOS_PER_BLOCK, PAYLOAD_PER_BLOCK, parse_cpulist, parse_numa_summary,
    select_idle_physical_cpu, summarize_repeat,
)
from run_glm53_scatter import HERE, save

SCHEMES = ("native", "ascendc-direct")
FIELDS = ("scheme", "round", "wall_ms", "submit_ms", "wait_ms", "cpu_ms", "bytes",
          "ios", "h2d_calls", "kernel_calls", "dst_upload_calls", "stream_sync_calls",
          "submit_cpu")


def run(cmd, log):
    with log.open("w") as f:
        print(shlex.join(cmd), file=f, flush=True)
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    if proc.returncode:
        raise SystemExit(f"{log} failed (rc={proc.returncode})\n{text[-3000:]}")
    return text


def build(out):
    roots = [os.getenv(k) for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH",
                                    "ASCEND_TOOLKIT_HOME")]
    roots += ["/usr/local/Ascend/cann/latest", "/usr/local/Ascend/ascend-toolkit/latest"]
    cann = next((Path(p) for p in roots if p and (Path(p) / "include/acl/acl_rt.h").is_file()
                 and (Path(p) / "lib64/libacl_rt.so").is_file()), None)
    if not cann or not shutil.which("bisheng"):
        raise SystemExit("Source CANN set_env.sh and check the A5 development toolkit (bisheng).")
    exe = out / "glm53_direct_h2d"
    run(["bisheng", "-std=c++17", "-O3", "--npu-arch=dav-3510", "-DGLM53_DIRECT_H2D",
         str(HERE / "glm53_direct_h2d.asc"), str(HERE / "glm53_mem_batch_compare.cc"),
         f"-I{cann}/include", f"-L{cann}/lib64", "-lacl_rt", "-o", str(exe)], out / "build.log")
    return exe


def parse(text, blocks, rounds, repeat, cpu):
    lines = text.splitlines()
    rows = []
    ios = blocks * IOS_PER_BLOCK
    for line in lines:
        if not line.startswith("sample="):
            continue
        fields = line[7:].split(",")
        if len(fields) != len(FIELDS):
            raise ValueError(line)
        name = fields[0]
        idx = SCHEMES.index(name)
        values = [name, int(fields[1]), *map(float, fields[2:6]), *map(int, fields[6:])]
        expected = [blocks * PAYLOAD_PER_BLOCK, ios, 0 if idx else ios,
                    4 if idx else 0, 4 if idx else 0, 4, cpu]
        if values[6:] != expected or values[2] <= 0:
            raise ValueError(f"unexpected counts, CPU or time: {line}")
        rows.append(dict(zip(FIELDS, values), scheme_id=idx + 1, repeat=repeat,
                         blocks=blocks, streams=4, mem_mode="mmap+MAPPED"))
    summaries = []
    for name in SCHEMES:
        case = [r for r in rows if r["scheme"] == name]
        if f"verified={name}" not in lines or [r["round"] for r in case] != list(range(rounds)):
            raise ValueError(f"missing verification or incomplete samples for {name}")
        summaries.append(summarize_repeat(case, parse_numa_summary(text)))
    return rows, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--numa-node", type=int, default=3)
    parser.add_argument("--cpu", type=int, help="default: select one idle core once")
    args = parser.parse_args()
    if not shutil.which("numactl"):
        raise SystemExit("numactl required for NUMA binding")
    node = args.numa_node
    cpus = Path(f"/sys/devices/system/node/node{node}/cpulist")
    cpu = args.cpu if args.cpu is not None else select_idle_physical_cpu(node)[0]
    if not cpus.is_file() or cpu not in parse_cpulist(cpus.read_text()) or cpu not in os.sched_getaffinity(0):
        raise SystemExit(f"CPU {cpu} unavailable on node {node}")
    out = Path(tempfile.mkdtemp(prefix="glm53-direct-", dir=Path.cwd()))
    print(f"output={out} device={args.device} node={node} cpu={cpu}", flush=True)
    exe = build(out)
    cmd = ["numactl", f"--physcpubind={cpu}", f"--membind={node}", str(exe), str(args.device)]

    def pair(tag, blocks, warmup, rounds, repeat):
        text = run(cmd + list(map(str, (blocks, warmup, rounds, repeat))), out / f"{tag}.log")
        print("\n".join(s for s in text.splitlines() if s.startswith(
            ("device=", "host_mem=", "numa_maps=", "verified="))), flush=True)
        return parse(text, blocks, rounds, repeat, cpu)

    pair("smoke", 4, 0, 1, 0)
    rows, summary = [], []
    for repeat in range(3):
        data, stats = pair(f"repeat-{repeat}", 512, 5, 20, repeat)
        rows.extend(data)
        summary.extend(stats)
        save(out / "rounds.csv", rows)
        save(out / "summary.csv", summary)
    metrics = ("GBps", "wall_p50_ms", "submit_p50_ms", "wait_p50_ms", "cpu_p50_ms")
    means = []
    for name in SCHEMES:
        stats = [r for r in summary if r["scheme"] == name]
        means.append(dict(scheme=name, **{k: statistics.mean(r[k] for r in stats) for k in metrics}))
        print(name, *(f"{k}={means[-1][k]:.3f}" for k in metrics))
    save(out / "means.csv", means)
    print(f"verified 6/6, bandwidth ratio B/A={means[1]['GBps']/means[0]['GBps']:.3f}")


if __name__ == "__main__":
    main()
