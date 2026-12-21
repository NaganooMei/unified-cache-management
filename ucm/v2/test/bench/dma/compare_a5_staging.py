# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A5 whole-block H2D: compare direct, batch and staged scatter copies.

Run python3 ucm/v2/test/bench/dma/compare_a5_staging.py --device 0 after
loading CANN. Every engine reads packed [task][io] host blocks and writes
disjoint [io][task] device slices. A task has 40 layers x 3 segments.
The full sweep needs up to 30 GiB host and 30 GiB + 480 MiB device payload.
Provision additional memory for runtime overhead. --quick tests only 4 KiB.

streams counts actual streams. Each bounce lane uses a single FIFO stream.
Each pipeline lane uses two streams and two alternating HBM buffers. Compare
bounce/1 vs pipeline/2 for a single lane, all engines at 4 for equal stream
budgets, and bounce/4 vs pipeline/8 for four lanes. The denominator for
effective GB/s is total wall time; count each payload byte only once.
Submit includes host-side enqueue and possible backpressure. Wait is the
remaining drain time, not isolated device execution time.
"""

import argparse
import csv
import tempfile
from pathlib import Path

from compare_a5 import BLOCK_TASKS, IOS_PER_LAYER, build, measure

LAYERS = 40
IO_COUNT = LAYERS * IOS_PER_LAYER
CASES = [
    ("naive", 1),
    ("batch", 1),
    ("bounce", 1),
    ("pipeline", 2),
    ("naive", 4),
    ("batch", 4),
    ("bounce", 4),
    ("pipeline", 4),
    ("pipeline", 8),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--bench", type=Path, help="reuse an existing bench_ascend_dma")
    parser.add_argument(
        "--quick", action="store_true", help="4 KiB, 1 warmup, 3 rounds"
    )
    parser.add_argument(
        "--max-round-mib", type=int, help="cap payload excluding staging"
    )
    args = parser.parse_args()
    sizes = [4096] if args.quick else [1 << i for i in range(9, 20)]
    warmup, rounds = (1, 3) if args.quick else (5, 20)
    limit = None if args.max_round_mib is None else args.max_round_mib << 20
    if limit is not None and limit < sizes[0] * BLOCK_TASKS * IO_COUNT:
        parser.error("--max-round-mib excludes all requested sizes")
    out = Path(tempfile.mkdtemp(prefix="a5-staging-", dir=Path.cwd())).resolve()
    print(f"Results: {out}", flush=True)
    bench = args.bench.resolve() if args.bench else build(out)
    failures = 0
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "bytes_per_io",
                "engine",
                "streams",
                "lanes",
                "tasks",
                "layers_per_task",
                "io_count_per_task",
                "bytes_per_round",
                "staging_bytes",
                "GBps",
                "p50_ms",
                "submit_p50_ms",
                "wait_p50_ms",
                "status",
            ]
        )
        for index, size in enumerate(sizes):
            payload = size * BLOCK_TASKS * IO_COUNT
            # Rotate the first engine so the same case is not always first.
            start = index % len(CASES)
            for engine, streams in CASES[start:] + CASES[:start]:
                lanes = streams // 2 if engine == "pipeline" else streams
                staging = (
                    streams * size * IO_COUNT if engine in ("bounce", "pipeline") else 0
                )
                row = [
                    size,
                    engine,
                    streams,
                    lanes,
                    BLOCK_TASKS,
                    LAYERS,
                    IO_COUNT,
                    payload,
                    staging,
                ]
                if limit is not None and payload > limit:
                    row.extend([""] * 4 + ["skipped: memory limit"])
                else:
                    sample = measure(
                        bench,
                        args.device,
                        engine,
                        size,
                        BLOCK_TASKS,
                        streams,
                        IO_COUNT,
                        0,
                        out,
                        warmup,
                        rounds,
                        scatter=True,
                    )
                    if sample is None:
                        failures += 1
                        row.extend([""] * 4 + ["failed"])
                    else:
                        row.extend([*sample, "ok"])
                writer.writerow(row)
                file.flush()
                print(*row, flush=True)
    print(f"Summary: {file.name}")
    if failures:
        raise SystemExit(f"{failures} failed cases. Check the per-run logs.")


if __name__ == "__main__":
    main()
