"""A5 GLM-5.3 whole-block scatter. Source CANN, then run with --device 0.

Native cases require g++ and CANN only. Triton cases also need the matching
torch, torch_npu and triton-ascend packages. No UCM installation required.
Each process runs verification and warmup before base and profiled samples.
"""

import argparse
import csv
import ctypes as ct
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = [16384, 512, 83968] * 2 + [16384, 512, 83968, 83968, 83968, 83968] * 19
# D2D engine, pipeline, submitters. Four independent lanes in every case.
CASES = {
    "async-bounce": (False, False, 1),
    "async-pipe-1t": (False, True, 1),
    "async-pipe-2t": (False, True, 2),
    "async-pipe-4t": (False, True, 4),
    "triton-bounce": (True, False, 1),
    "triton-pipe": (True, True, 1),
}
U64P = ct.POINTER(ct.c_uint64)
Prepare = ct.CFUNCTYPE(ct.c_int, U64P, U64P)
Launch = ct.CFUNCTYPE(ct.c_int, ct.c_int)


class Sample(ct.Structure):
    _fields_ = [
        ("elapsed_ms", ct.c_double),
        ("submit_ms", ct.c_double),
        ("submit_cpu_sum_ms", ct.c_double),
        ("h2d_cpu_sum_ms", ct.c_double),
        ("scatter_cpu_sum_ms", ct.c_double),
        ("max_worker_scatter_wall_ms", ct.c_double),
        ("h2d_calls", ct.c_uint64),
        ("scatter_calls", ct.c_uint64),
    ]


def run_child(args):
    use_kernel, pipeline, threads = CASES[args.case]
    streams, prepare, launch = None, Prepare(), Launch()
    if use_kernel:
        from glm53_scatter_triton import Scatter

        kernel = Scatter(args.device, args.blocks, SIZES)
        streams = (ct.c_void_p * 4)(*kernel.handles)
        prepare, launch = Prepare(kernel.prepare), Launch(kernel.launch)

    run = ct.CDLL(str(args.lib)).RunScatter
    run.argtypes = [ct.c_int] * 6 + [
        ct.POINTER(ct.c_int32),
        ct.POINTER(ct.c_void_p),
        Prepare,
        Launch,
        ct.POINTER(Sample),
    ]
    run.restype = ct.c_int
    data = (Sample * (2 * args.rounds))()
    rc = run(
        args.device,
        args.blocks,
        threads,
        int(pipeline),
        args.warmup,
        args.rounds,
        (ct.c_int32 * len(SIZES))(*SIZES),
        streams,
        prepare,
        launch,
        data,
    )
    if rc:
        raise RuntimeError(f"{args.case} failed rc={rc}")
    samples = []
    for i, sample in enumerate(data):
        if (
            sample.h2d_calls != args.blocks
            or sample.scatter_calls != args.blocks * (1 if use_kernel else len(SIZES))
            or not (0 < sample.submit_ms <= sample.elapsed_ms)
        ):
            raise RuntimeError(f"Invalid timing or transfer count in sample {i}")
        profile = int(i >= args.rounds)
        row = dict(
            case=args.case,
            streams=8 if pipeline else 4,
            threads=threads,
            blocks=args.blocks,
            bytes=args.blocks * sum(SIZES),
            profile=profile,
            round=1 + i % args.rounds,
        )
        for key, _ in Sample._fields_:
            measured = profile or key in (
                "elapsed_ms",
                "submit_ms",
                "h2d_calls",
                "scatter_calls",
            )
            row[key] = getattr(sample, key) if measured else None
        row["wait_ms"] = sample.elapsed_ms - sample.submit_ms
        samples.append(row)
    print("verification passed")
    print("samples=" + json.dumps(samples))


def build(out):
    roots = [
        os.environ.get(k)
        for k in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_TOOLKIT_HOME")
    ]
    roots += [
        "/usr/local/Ascend/cann-9.3.0.P257",
        "/usr/local/Ascend/cann/latest",
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    cann = next(
        (
            Path(p)
            for p in roots
            if p
            and (Path(p) / "include/acl/acl_rt.h").is_file()
            and (Path(p) / "lib64/libacl_rt.so").is_file()
        ),
        None,
    )
    if not cann:
        raise SystemExit(
            "Source CANN set_env.sh or point ASCEND_HOME_PATH at the development toolkit"
        )
    lib = out / "glm53_scatter.so"
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-pthread",
        str(HERE / "glm53_scatter.cc"),
        "-I" + str(cann / "include"),
        "-L" + str(cann / "lib64"),
        "-lacl_rt",
        "-o",
        str(lib),
    ]
    print("CANN", cann, flush=True)
    with (out / "build.log").open("w") as log:
        print(cmd, file=log, flush=True)
        if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode:
            raise SystemExit((out / "build.log").read_text(errors="replace"))
    return lib, cann


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(samples, repeat):
    base = [s for s in samples if not s["profile"]]
    prof = [s for s in samples if s["profile"]]
    s = base[0]

    def med(k, rows=base):
        return statistics.median(r[k] for r in rows)

    avg = statistics.mean(r["elapsed_ms"] for r in base)
    return dict(
        case=s["case"],
        repeat=repeat,
        threads=s["threads"],
        streams=s["streams"],
        blocks=s["blocks"],
        h2d_calls=s["h2d_calls"],
        scatter_calls=s["scatter_calls"],
        GBps=s["bytes"] / 1e6 / avg,
        total_p50_ms=med("elapsed_ms"),
        submit_p50_ms=med("submit_ms"),
        wait_p50_ms=med("wait_ms"),
        submit_cpu_sum_p50_ms=med("submit_cpu_sum_ms", prof),
        h2d_cpu_sum_p50_ms=med("h2d_cpu_sum_ms", prof),
        scatter_cpu_sum_p50_ms=med("scatter_cpu_sum_ms", prof),
        max_worker_scatter_wall_p50_ms=med("max_worker_scatter_wall_ms", prof),
        profile_delta_pct=100 * (med("elapsed_ms", prof) / med("elapsed_ms") - 1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--suite", choices=("all", "native", "triton"), default="all")
    p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    p.add_argument("--lib", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if (
        not 4 <= args.blocks <= 512
        or args.blocks % 4
        or args.device < 0
        or args.warmup < 0
        or min(args.rounds, args.repeats) < 1
    ):
        p.error(
            "blocks must be a multiple of 4 in [4,512], device/warmup nonnegative, rounds/repeats positive"
        )
    if args.case:
        return run_child(args)
    out = Path(tempfile.mkdtemp(prefix="glm53-scatter-", dir=Path.cwd())).resolve()
    print("Results:", out, flush=True)
    with (out / "environment.log").open("w") as log:
        print(sys.version, sys.argv, vars(args), file=log, flush=True)
        for cmd in (["git", "-C", str(HERE), "rev-parse", "HEAD"], ["npu-smi", "info"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    lib, cann = build(out)
    env = dict(os.environ, TASK_QUEUE_ENABLE="0", PYTHONDONTWRITEBYTECODE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(cann / "lib64"), env.get("LD_LIBRARY_PATH")])
    )
    cases = [
        c
        for c, (kernel, _, _) in CASES.items()
        if args.suite == "all" or kernel == (args.suite == "triton")
    ]
    rows, failed = [], []
    # Interleave repeats across cases. A missing Triton installation must not
    # invalidate the independent native measurements.
    for repeat in range(1, args.repeats + 1):
        for case in cases:
            if case in failed:
                continue
            stem = out / f"{case}-{repeat}"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--case",
                case,
                "--lib",
                str(lib),
                "--device",
                str(args.device),
                "--blocks",
                str(args.blocks),
                "--warmup",
                str(args.warmup),
                "--rounds",
                str(args.rounds),
            ]
            print(f"{case} repeat {repeat}/{args.repeats}", flush=True)
            with stem.with_suffix(".log").open("w") as log:
                result = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, env=env
                )
            text = stem.with_suffix(".log").read_text(errors="replace")
            payload = [
                line[8:] for line in text.splitlines() if line.startswith("samples=")
            ]
            if (
                result.returncode
                or len(payload) != 1
                or "verification passed" not in text
            ):
                print(
                    f"FAILED {case} rc={result.returncode}\n{text[-1400:]}", flush=True
                )
                failed.append(case)
                continue
            samples = json.loads(payload[0])
            save(stem.with_suffix(".csv"), samples)
            row = summarize(samples, repeat)
            rows.append(row)
            save(out / "summary.csv", rows)
            print(
                f"  {row['GBps']:.2f} GB/s  P50 {row['total_p50_ms']:.3f} ms",
                flush=True,
            )
    means = []
    for case in cases:
        if case in failed:
            continue
        group = [r for r in rows if r["case"] == case]
        means.append(
            {
                k: (
                    v
                    if k
                    in (
                        "case",
                        "threads",
                        "streams",
                        "blocks",
                        "h2d_calls",
                        "scatter_calls",
                    )
                    else statistics.mean(r[k] for r in group)
                )
                for k, v in group[0].items()
                if k != "repeat"
            }
        )
    if means:
        save(out / "means.csv", means)
        print((out / "means.csv").read_text())
    print("Results:", out)
    if failed:
        raise SystemExit("Incomplete experiments: " + ", ".join(failed))


if __name__ == "__main__":
    main()
