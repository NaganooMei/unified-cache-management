# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run the GLM-5.3 A5 comparison with and without submit-thread clocks."""
import argparse
import csv
import os
import re
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path

from compare_a5 import build

SIZES = [16384, 512, 83968] * 2 + [16384, 512, 83968, 83968, 83968, 83968] * 19
CASES = {"naive": 4, "batch": 4, "bounce": 4, "pipeline": 8}
PHASES = ["h2d", "d2d", "events", "other", "wait"]
LABELS = ["H2D 下发", "D2D 下发", "事件操作", "其他提交", "完成等待"]
COLORS = ["#2066ac", "#cf561a", "#714699", "#638093", "#268470"]
CLOCKS = ["wall", "cpu"]
KEYS = [
    f"{p}_{c}_ms" for p in ["total", "submit", "h2d", "d2d", "events"] for c in CLOCKS
]
COUNTS = ["h2d_calls", "d2d_calls", "event_calls"]


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_case(out, bench, device, engine, repeat, timed, blocks, warmup, rounds):
    log = out / f"{engine}-{repeat}-{'profile' if timed else 'base'}.log"
    cmd = [
        str(bench),
        "--device",
        str(device),
        "--engine",
        engine,
        "--host-mem",
        "aclrt",
        "--direction",
        "h2d",
        "--scatter",
        "--verify",
        "--align-host-4k",
        "--streams",
        str(CASES[engine]),
        "--tasks",
        str(blocks),
        "--io-count",
        str(len(SIZES)),
        "--io-size",
        ",".join(map(str, SIZES)),
        "--warmup",
        str(warmup),
        "--rounds",
        str(rounds),
    ]
    env = os.environ.copy()
    env.pop("UCM_BENCH_HOST_TIMING", None)
    if timed:
        env["UCM_BENCH_HOST_TIMING"] = "1"
    print(log.name, flush=True)
    with log.open("w") as f:
        print(
            ("UCM_BENCH_HOST_TIMING=1 " if timed else "") + shlex.join(cmd),
            file=f,
            flush=True,
        )
        ret = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    samples = re.findall(
        r"^round \d+/\d+: (\d+) bytes in ([\d.]+) ms, [\d.]+ GB/s, submit ([\d.]+) ms, wait ([\d.]+) ms",
        text,
        re.M,
    )
    profiles = re.findall(r"^host_ns (.+)$", text, re.M)
    if (
        ret.returncode
        or "verification passed" not in text
        or len(samples) != rounds
        or len(profiles) != rounds * int(timed)
        or "host stride      : 6905856" not in text
        or "device layout    : [io][task]" not in text
    ):
        raise RuntimeError(f"failed run or incomplete output: {log}")
    rows = []
    for i, (size, ms, submit, wait) in enumerate(samples):
        if int(size) != sum(SIZES) * blocks:
            raise ValueError(f"wrong payload in {log}")
        row = dict(
            engine=engine,
            streams=CASES[engine],
            blocks=blocks,
            repeat=repeat,
            round=i + 1,
            profile=int(timed),
            bytes=int(size),
            elapsed_ms=float(ms),
            enqueue_ms=float(submit),
            drain_ms=float(wait),
        )
        row.update(
            dict.fromkeys(
                KEYS
                + COUNTS
                + ["wait_wall_ms", "other_wall_ms", "wait_cpu_ms", "other_cpu_ms"],
                None,
            )
        )
        if timed:
            raw = list(map(int, profiles[i].split()))
            expected = [
                blocks * (len(SIZES) if engine == "naive" else 1),
                blocks * len(SIZES) if engine in ("bounce", "pipeline") else 0,
                blocks if engine != "pipeline" else 3 * blocks + max(0, blocks - 8),
            ]
            if raw[len(KEYS) :] != expected:
                raise ValueError(f"bad call counts {raw} in {log}")
            row.update(zip(KEYS, [x / 1e6 for x in raw[: len(KEYS)]]))
            row.update(zip(COUNTS, expected))
            for c in CLOCKS:

                def value(p):
                    return row[f"{p}_{c}_ms"]

                row[f"wait_{c}_ms"] = value("total") - value("submit")
                row[f"other_{c}_ms"] = value("submit") - sum(
                    value(p) for p in PHASES[:3]
                )
                if row[f"other_{c}_ms"] < -0.00001:
                    raise ValueError(f"overlapping scope clocks in {log}")
        rows.append(row)
    return rows


def summarize(rows):
    results = []
    for engine in CASES:
        cases = [r for r in rows if r["engine"] == engine]
        profile = [r for r in cases if r["profile"]]
        base = [r for r in cases if not r["profile"]]
        avg = lambda key: statistics.mean(r[key] for r in profile)
        elapsed = statistics.mean(r["elapsed_ms"] for r in base)
        result = dict(
            engine=engine,
            streams=CASES[engine],
            blocks=base[0]["blocks"],
            base_GBps=base[0]["bytes"] / 1e6 / elapsed,
            base_ms=elapsed,
            base_p50_ms=statistics.median(r["elapsed_ms"] for r in base),
            profile_delta_pct=100 * (avg("elapsed_ms") / elapsed - 1),
        )
        for c in CLOCKS:
            total = avg(f"total_{c}_ms")
            result[f"total_{c}_ms"] = total
            result[f"submit_{c}_ms"] = avg(f"submit_{c}_ms")
            for p in PHASES:
                key = f"{p}_{c}_ms"
                result[key] = avg(key)
                result[f"{p}_{c}_pct"] = 100 * result[key] / total if total else 0
        result["d2d_cpu_over_e2e_pct"] = (
            100 * result["d2d_cpu_ms"] / result["total_wall_ms"]
        )
        result.update({k: profile[0][k] for k in COUNTS})
        results.append(result)
    return results


def report(out, summary):
    h = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>GLM-5.3 · A5 H2D</title>
    <style>body{max-width:1080px;margin:32px auto;background:#f4f7fa;color:#162f44;font:15px/1.65 'Segoe UI','Microsoft Yahei',sans-serif;font-variant-numeric:tabular-nums;padding:0 12px}
    section{background:white;padding:20px;margin:18px 0;border:1px solid #dee7ee;border-radius:12px;overflow:auto}
    h1,h2{margin:0 0 6px}h2{font-size:19px}p{color:#415969;margin:6px 0}
    table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}
    th,td{border-bottom:1px solid #dce3ea;padding:7px}td:first-child,th:first-child{text-align:left}
    .bar{display:flex;align-items:center;margin:14px 0}.bar b{width:95px}.bar div{flex:1;display:flex;background:#f1f5f9}.bar span{white-space:nowrap;margin-left:12px;width:82px;text-align:right}
    i{height:32px;line-height:32px;text-align:center;font-style:normal;font-weight:600;color:white}
    .accent{color:#ad4417;font-weight:700}.legend{display:inline-block;margin-right:18px}</style>"""
    h += f'<h1>GLM-5.3　单卡 H2D 主机耗时</h1><p>每轮 {summary[0]["blocks"]} 个 block　·　120 IO / block　·　4 组并行传输　·　Pipeline 共 8 条流</p>'
    h += "<section><h2>D2D 下发占整轮多久？</h2><table><tr><th>方案</th><th>基准 GB/s</th><th>基准 P50 ms</th><th>打点前后均值变化</th><th>D2D 墙钟 / 整轮</th><th>D2D CPU / 线程 CPU</th></tr>"
    for r in summary:
        h += f'<tr><td>{r["engine"]}</td><td>{r["base_GBps"]:.2f}</td><td>{r["base_p50_ms"]:.2f}</td><td>{r["profile_delta_pct"]:+.2f}%</td><td class="accent">{r["d2d_wall_pct"]:.2f}%</td><td>{r["d2d_cpu_pct"]:.2f}%</td></tr>'
    h += "</table><p>基准关闭分段打点。占比用打点轮次各段累计时间除以同一批轮次总时间。打点前后差异也包含运行波动。</p></section>"
    for c, title in zip(
        CLOCKS, ["从开始提交到全部完成 · 墙钟时间", "提交线程实际占用 CPU 的时间"]
    ):
        h += f"<section><h2>{title}</h2>"
        for label, col in zip(LABELS, COLORS):
            h += f'<span class="legend"><b style="color:{col}">■</b> {label}</span>'
        peak = max(r[f"total_{c}_ms"] for r in summary) or 1
        for r in summary:
            h += f'<div class="bar"><b>{r["engine"]}</b><div>'
            for p, col, l in zip(PHASES, COLORS, LABELS):
                ms = r[f"{p}_{c}_ms"]
                pct = r[f"{p}_{c}_pct"]
                txt = f"{pct:.1f}%" if ms / peak > 0.12 else ""
                h += f'<i title="{l} {ms:.3f} ms / {pct:.2f}%" style="background:{col};width:{max(0,ms/peak*100)}%">{txt}</i>'
            h += f'</div><span>{r[f"total_{c}_ms"]:.2f} ms</span></div>'
        h += (
            "<table><tr><th>均值 (ms)</th>"
            + "".join(f"<th>{l}</th>" for l in LABELS)
            + "</tr>"
        )
        for r in summary:
            h += (
                f'<tr><td>{r["engine"]}</td>'
                + "".join("<td>%.3f</td>" % r[f"{p}_{c}_ms"] for p in PHASES)
                + "</tr>"
            )
        h += "</table></section>"
    h += "<p>橙色为每个 block 的 D2D 下发循环，包含循环与 API 调用。事件操作包括 RecordEvent 和 StreamWaitEvent。其他提交包括描述符构造、任务管理和计时开销。完成等待包括逐任务 SynchronizeEvent 和回收。线程 CPU 时间不含被调度出 CPU 的时间及其他线程。两张图不可相加，均不代表 SDMA 执行时间。</p></html>"
    (out / "report.html").write_text(h, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", required=True, type=int)
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--smoke", action="store_true", help="small correctness check only")
    args = ap.parse_args()
    blocks, warmup, rounds, reps = (13, 1, 2, 1) if args.smoke else (512, 5, 20, 3)
    out = Path(tempfile.mkdtemp(prefix="glm53-host-", dir=Path.cwd())).resolve()
    print(out, flush=True)
    bench = args.bench.resolve() if args.bench else build(out)
    rows = []
    for rep in range(reps):
        names = list(CASES)
        for i, name in enumerate(names[rep:] + names[:rep]):
            first = bool((i + rep) % 2)
            for timed in (first, not first):
                rows += run_case(
                    out, bench, args.device, name, rep, timed, blocks, warmup, rounds
                )
                save(out / "rounds.csv", rows)
    summary = summarize(rows)
    save(out / "summary.csv", summary)
    report(out, summary)
    print(out / "report.html")


if __name__ == "__main__":
    main()
