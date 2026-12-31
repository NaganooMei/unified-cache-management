# SPDX-License-Identifier: Apache-2.0
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_dma_v3 as dv3


def fake_cpus(count):
    return [288 + i for i in range(count)]


def mock_execute(cmd, log, timeout, env):
    engine = cmd[-6]
    size = int(env["GLM53_QUEUE"])
    assert cmd[4:7] == ["0", "3", "512"] and cmd[-5:] == ["2m-both", "whole", "0", "0", "0"]
    assert env["GLM53_STRICT"] == env["GLM53_WINDOW"] == "1"
    lines = [
        f"queue_probe={size}",
        "host_mem=2m-both host_bytes=3535798272",
        f"window=1 strict=1 trace={int('GLM53_TRACE' in env)}",
    ]
    if engine == "david":
        assert cmd[:3] == ["numactl", "--physcpubind=288", "--membind=3"]
        rt_sq = int("GLM53_DAVID_RT_SQ" in env)
        retry = int("GLM53_DAVID_RETRY" in env)
        head_upd = int(env.get("GLM53_DAVID_HEAD_UPDATE", "0"))
        queues = int(env.get("GLM53_DAVID_QUEUES", "1"))
        lines.append(
            f"david_sdma=1 stream_id=61 sqe_type=11 rt_sq={rt_sq} retry={retry} "
            f"head_update={head_upd} queues={queues}"
        )
        drains, reports = dv3.expected_david_waves(queues)
        calls = dv3.IOS // size + 30
        wall = 157.0 / min(queues, 2)
        for i in range(int(cmd[8])):
            lines += [
                f"queue_sample={i},0,0.42,0,{wall - 4.0:.3f},61440,{calls},{drains},{reports}",
                f"david_retries={i},0",
                f"sample={i},{wall:.3f},{wall - 2.5:.3f},2.5,6.3,0,3535011840,61440,0,0,0,0,0,61440,{queues},{drains * 10},288",
            ]
        return "\n".join(lines + ["verified=david"])

    threads = int(env["GLM53_UB_THREADS"])
    cpus = env["GLM53_UB_CPUS"]
    assert cmd[:3] == ["numactl", f"--physcpubind={cpus}", "--membind=3"]
    assert len(cpus.split(",")) == threads and cpus.startswith("288")
    assert size == dv3.WINDOW_64BLK
    cqe = int("GLM53_UB_CQE" in env)
    lines.append(f"ub_config threads={threads} cqe={cqe} main_cpu=288")
    conv_ms = 68.5 / threads
    cpu_ms = 90.0 + 4.0 * threads
    for i in range(int(cmd[8])):
        lines += [
            f"queue_sample={i},{conv_ms:.3f},0.2,0,31.0,61440,64,8,{64 * cqe}",
            f"sample={i},{conv_ms + 38:.3f},{conv_ms + 33:.3f},5.0,{cpu_ms:.3f},0,3535011840,61440,0,0,0,0,128,64,8,80,288",
        ]
    return "\n".join(lines + ["verified=hal"])


class DmaV3Tests(unittest.TestCase):
    def test_expected_david_waves(self):
        self.assertEqual(dv3.expected_david_waves(1), (60, 60))
        self.assertEqual(dv3.expected_david_waves(2), (30, 60))
        self.assertEqual(dv3.expected_david_waves(4), (15, 60))
        self.assertEqual(dv3.expected_david_waves(8), (8, 64))

    def test_full_v3_run(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dv3, "build", return_value="exe"), \
                patch.object(dv3, "execute", side_effect=mock_execute), patch("builtins.print"):
            runner = dv3.Runner(Path(d), None, cpus_fn=fake_cpus)
            self.assertEqual(runner.start(), 0)
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            names = [m["case"] for m in means]
            self.assertEqual(names, [
                "david-a3-q1-b256",
                "david-a3-q2-b256",
                "david-a3-q4-b256",
                "david-a3-q8-b256",
                "ub-64blk-cqe-t1",
                "ub-64blk-cqe-t4",
                "ub-64blk-cqe-t8",
            ])
            self.assertEqual(len(runner.raw), 7 * 60)
            report = (Path(d) / "REPORT.md").read_text()
            self.assertIn("david-a3-q8-b256", report)
            self.assertIn("ub-64blk-cqe-t8", report)

    def test_q8_failure_keeps_q1_q2_q4_and_ub_runs(self):
        def partial(cmd, log, timeout, env):
            if cmd[-6] == "david" and env.get("GLM53_DAVID_QUEUES") == "8":
                raise RuntimeError("stream limit")
            return mock_execute(cmd, log, timeout, env)

        with tempfile.TemporaryDirectory() as d, patch.object(dv3, "build", return_value="exe"), \
                patch.object(dv3, "execute", side_effect=partial), patch("builtins.print"):
            runner = dv3.Runner(Path(d), None, cpus_fn=fake_cpus)
            self.assertEqual(runner.start(), 2)
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            self.assertEqual([m["case"] for m in means], [
                "david-a3-q1-b256",
                "david-a3-q2-b256",
                "david-a3-q4-b256",
                "ub-64blk-cqe-t1",
                "ub-64blk-cqe-t4",
                "ub-64blk-cqe-t8",
            ])

    def test_decode_david_v3_rejects_bad_queues_or_cqe(self):
        spec = dv3.DAVID_V3_SPECS[3]  # q8: drains=8, reports=64
        env = dict(
            GLM53_QUEUE="256", GLM53_WINDOW="1", GLM53_STRICT="1", GLM53_CQE="1",
            GLM53_DAVID_RETRY="1", GLM53_DAVID_HEAD_UPDATE="64",
            GLM53_DAVID_RT_SQ="1", GLM53_DAVID_QUEUES="8",
        )
        cmd = ["numactl", "--physcpubind=288", "--membind=3", "exe", "0", "3", "512", "0", "1",
               "0", "david", "2m-both", "whole", "0", "0", "0"]
        txt = mock_execute(cmd, None, 0, env)
        with self.assertRaises(ValueError):
            dv3.decode_david_v3(dv3.Case("david", "2m-both", streams=0), txt.replace(",8,64", ",8,63"), spec, 1)
        with self.assertRaises(ValueError):
            dv3.decode_david_v3(dv3.Case("david", "2m-both", streams=0), txt.replace(",61440,8,80", ",61440,4,80"), spec, 1)


if __name__ == "__main__":
    unittest.main()
