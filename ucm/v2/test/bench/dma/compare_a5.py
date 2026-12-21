# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare naive and batch H2D with 512 block tasks and 3 IOs per task.

After loading CANN, run: python3 ucm/v2/test/bench/dma/compare_a5.py --device 0
Each size uses the same 1536 segments for both engines, with contiguous buffers.
Use --bench PATH to reuse an existing binary.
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
BLOCK_TASKS = 65536 // 128
IOS_PER_BLOCK = 3
FULL_ROUND_BYTES = 64 << 20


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


def measure(
    bench, device, engine, size, tasks, streams, count, rep, out, warmup, rounds
):
    round_bytes = size * tasks * count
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
        str(warmup),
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
        or any(int(n) != round_bytes for n, _ in times)
    ):
        print(f"FAILED {log}", flush=True)
        return None
    return float(avg[1]), statistics.median(float(ms) for _, ms in times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--bench", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--quick", action="store_true", help="4 KiB block-workload smoke test"
    )
    mode.add_argument("--full", action="store_true", help="original fixed 64 MiB sweep")
    args = parser.parse_args()
    out = Path(tempfile.mkdtemp(prefix="a5-dma-", dir=Path.cwd())).resolve()
    print(f"Results: {out}", flush=True)
    bench = args.bench.resolve() if args.bench else build(out)
    if args.full:
        sizes = [1 << i for i in range(9, 23)]
        configs = [(1, 1), (16, 1), (16, 4), (16, 16)]
        warmup, rounds, repeats = 10, 50, 3
    else:
        sizes = [4096] if args.quick else [1 << i for i in range(9, 20)]
        configs = [(BLOCK_TASKS, streams) for streams in (1, 4, 16, 32)]
        warmup, rounds, repeats = (1, 3, 1) if args.quick else (5, 20, 1)
    failures = 0
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "bytes_per_io",
                "tasks",
                "streams",
                "io_count_per_task",
                "bytes_per_round",
                "naive_GBps",
                "batch_GBps",
                "batch_over_naive",
                "naive_p50_ms",
                "batch_p50_ms",
                "status",
            ]
        )
        for size_index, size in enumerate(sizes):
            for config_index, (tasks, streams) in enumerate(configs):
                count = (
                    FULL_ROUND_BYTES // (size * tasks) if args.full else IOS_PER_BLOCK
                )
                values = {"naive": [], "batch": []}
                for rep in range(repeats):
                    # Alternate order to limit systematic first-run effects.
                    reverse = (size_index + config_index + rep) % 2
                    for name in reversed(values) if reverse else values:
                        sample = measure(
                            bench,
                            args.device,
                            name,
                            size,
                            tasks,
                            streams,
                            count,
                            rep,
                            out,
                            warmup,
                            rounds,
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
                    count,
                    size * tasks * count,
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
