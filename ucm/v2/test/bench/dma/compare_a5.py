# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Build the A5 benchmark and compare verified, equal-byte H2D transfers.

After loading CANN, run: python3 ucm/v2/test/bench/dma/compare_a5.py --device 0
Use --bench PATH to reuse an existing binary, or --quick for a short smoke test.
"""

import argparse
import csv
import re
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
ROUND_BYTES = 64 << 20


def build(out):
    folder = out / "build"
    with (out / "build.log").open("w") as log:
        for cmd in (
            [
                "cmake",
                "-S",
                ROOT,
                "-B",
                folder,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DUCM_MAJOR_VERSION=2",
                "-DRUNTIME_ENVIRONMENT=ascend-a5",
                "-DBUILD_UNIT_TESTS=ON",
                "-DBUILD_WITH_ASAN=OFF",
            ],
            ["cmake", "--build", folder, "--target", "bench_ascend_dma", "-j4"],
        ):
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Build failed, see {log.name}")
    return folder / "ucm/v2/test/bench/dma/bench_ascend_dma"


def measure(bench, device, engine, size, tasks, streams, rep, out, quick):
    count = ROUND_BYTES // (size * tasks)
    rounds = 3 if quick else 50
    log = out / f"{size}_{tasks}_{streams}_{rep}_{engine}.log"
    cmd = [
        str(bench),
        "--device",
        str(device),
        "--engine",
        engine,
        "--verify",
        "--host-mem",
        "aclrt",
        "--direction",
        "h2d",
        "--io-size",
        str(size),
        "--tasks",
        str(tasks),
        "--streams",
        str(streams),
        "--io-count",
        str(count),
        "--warmup",
        "1" if quick else "10",
        "--rounds",
        str(rounds),
    ]
    with log.open("w") as file:
        print(shlex.join(cmd), file=file, flush=True)
        result = subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    times = re.findall(r"^round \d+/\d+: (\d+) bytes in ([\d.]+) ms,", text, re.M)
    avg = re.search(r"^bandwidth: ([\d.]+) GB/s avg", text, re.M)
    if (
        result.returncode
        or "verification passed" not in text
        or not avg
        or len(times) != rounds
        or any(int(n) != ROUND_BYTES for n, _ in times)
    ):
        print(f"FAILED {log}", flush=True)
        return None
    return float(avg[1]), statistics.median(float(ms) for _, ms in times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    out = Path(tempfile.mkdtemp(prefix="a5-dma-", dir=Path.cwd())).resolve()
    print(f"Results: {out}", flush=True)
    bench = args.bench.resolve() if args.bench else build(out)
    sizes = [4096] if args.quick else [1 << i for i in range(9, 23)]
    configs = [(1, 1), (16, 16)] if args.quick else [(1, 1), (16, 1), (16, 4), (16, 16)]
    repeats = 1 if args.quick else 3
    failures = 0
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "bytes_per_io",
                "tasks",
                "streams",
                "io_count_per_task",
                "naive_GBps",
                "batch_GBps",
                "batch_over_naive",
                "naive_p50_ms",
                "batch_p50_ms",
                "status",
            ]
        )
        for size in sizes:
            for tasks, streams in configs:
                values = {"naive": [], "batch": []}
                for rep in range(repeats):
                    # Alternate order to limit systematic first-run effects.
                    for name in list(values) if rep % 2 == 0 else reversed(values):
                        sample = measure(
                            bench,
                            args.device,
                            name,
                            size,
                            tasks,
                            streams,
                            rep,
                            out,
                            args.quick,
                        )
                        if sample is not None:
                            values[name].append(sample)
                failed = [k for k, v in values.items() if len(v) != repeats]
                failures += bool(failed)
                stats = [
                    (
                        tuple(statistics.median(x) for x in zip(*v))
                        if len(v) == repeats
                        else ("", "")
                    )
                    for v in values.values()
                ]
                (naive, n_ms), (batch, b_ms) = stats
                ratio = round(batch / naive, 4) if not failed and naive else ""
                row = [
                    size,
                    tasks,
                    streams,
                    ROUND_BYTES // (size * tasks),
                    naive,
                    batch,
                    ratio,
                    n_ms,
                    b_ms,
                    "failed " + ",".join(failed) if failed else "ok",
                ]
                writer.writerow(row)
                file.flush()
                print(*row, flush=True)
    print(f"Summary: {file.name}")
    if failures:
        raise SystemExit(f"{failures} incomplete comparisons. Check the per-run logs.")


if __name__ == "__main__":
    main()
