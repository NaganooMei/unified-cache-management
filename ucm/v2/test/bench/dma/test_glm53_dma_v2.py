# SPDX-License-Identifier: Apache-2.0
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_dma_v2 as dv2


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
        lines.append(
            f"david_sdma=1 stream_id=2 sqe_type=11 rt_sq={rt_sq} retry={retry} head_update={head_upd}"
        )
        drains = dv2.IOS // 1024
        # Simulate Runtime SQ depth=2049 ring wrap splitting ~30 batches.
        calls = dv2.IOS // size + (30 if rt_sq else 0)
        reports = drains
        for i in range(int(cmd[8])):
            lines += [
                f"queue_sample={i},0,2.5,0,1.5,61440,{calls},{drains},{reports}",
                f"david_retries={i},{3 if retry else 0}",
                f"sample={i},95,88,7,80,0,3535011840,61440,0,0,0,0,0,61440,1,60,288",
            ]
        return "\n".join(lines + ["verified=david"])

    threads = int(env["GLM53_UB_THREADS"])
    cpus = env["GLM53_UB_CPUS"]
    assert cmd[:3] == ["numactl", f"--physcpubind={cpus}", "--membind=3"]
    assert len(cpus.split(",")) == threads and cpus.startswith("288")
    cqe = int("GLM53_UB_CQE" in env)
    lines.append(f"ub_config threads={threads} cqe={cqe} main_cpu=288")
    conv_ms = 68.0 / threads
    cpu_ms = 75.0 + 2.0 * threads
    for i in range(int(cmd[8])):
        lines += [
            f"queue_sample={i},{conv_ms:.3f},1.2,0,0,61440,8,1,{8 * cqe}",
            f"sample={i},{conv_ms + 30:.3f},{conv_ms + 5:.3f},25,{cpu_ms:.3f},0,3535011840,61440,0,0,0,0,120,8,8,20,288",
        ]
    return "\n".join(lines + ["verified=hal"])


class DmaV2Tests(unittest.TestCase):
    def test_select_node3_cpus(self):
        cpus = dv2.select_node3_cpus(8, base_cpu=288, allowed=set(range(288, 384)), node_cpus=list(range(288, 384)))
        self.assertEqual(cpus, list(range(288, 296)))
        with self.assertRaises(ValueError):
            dv2.select_node3_cpus(8, base_cpu=288, allowed={288, 289}, node_cpus=list(range(288, 384)))

    def test_full_run_prefers_a3_for_b256(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dv2, "build", return_value="exe"), \
                patch.object(dv2, "execute", side_effect=mock_execute), patch("builtins.print"):
            runner = dv2.Runner(Path(d), None, cpus_fn=fake_cpus)
            self.assertEqual(runner.start(), 0)
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            names = [m["case"] for m in means]
            self.assertEqual(names, [
                "david-a1-hal-retry-b64",
                "david-a2-hal-head64-b64",
                "david-a3-rt-head64-b64",
                "david-a3-rt-head64-b256",
                "ub-b1-61440-cqe-t1",
                "ub-b2-61440-cqe-t4",
                "ub-b3-61440-cqe-t8",
            ])
            self.assertEqual(len(runner.raw), 7 * 60)
            report = (Path(d) / "REPORT.md").read_text()
            self.assertIn("david-a3-rt-head64-b256", report)
            self.assertIn("ub-b3-61440-cqe-t8", report)

    def test_a1_a2_fail_a3_passes_and_b1_fails_skips_b2_b3(self):
        def selective(cmd, log, timeout, env):
            engine = cmd[-6]
            if engine == "david" and "GLM53_DAVID_RT_SQ" not in env:
                raise RuntimeError("rc=14 timeout")
            if engine == "hal" and env.get("GLM53_UB_THREADS") == "1":
                raise RuntimeError("verification failed ub_delayed_match=1")
            return mock_execute(cmd, log, timeout, env)

        with tempfile.TemporaryDirectory() as d, patch.object(dv2, "build", return_value="exe"), \
                patch.object(dv2, "execute", side_effect=selective), patch("builtins.print"):
            runner = dv2.Runner(Path(d), None, cpus_fn=fake_cpus)
            self.assertEqual(runner.start(), 2)
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            self.assertEqual([m["case"] for m in means], [
                "david-a3-rt-head64-b64",
                "david-a3-rt-head64-b256",
            ])
            skipped = [r["case"] for r in runner.status if r["status"] == "skipped"]
            self.assertEqual(skipped, ["ub-b2-61440-cqe-t4", "ub-b3-61440-cqe-t8"])

    def test_decode_rejects_bad_cqe_or_retry_lines(self):
        spec_d = dv2.DAVID_ABLATION[1]
        env_d = dict(
            GLM53_QUEUE="64", GLM53_WINDOW="1", GLM53_STRICT="1", GLM53_CQE="1",
            GLM53_DAVID_RETRY="1", GLM53_DAVID_HEAD_UPDATE="64",
        )
        cmd_d = ["numactl", "--physcpubind=288", "--membind=3", "exe", "0", "3", "512", "0", "1",
                 "0", "david", "2m-both", "whole", "0", "0", "0"]
        txt_d = mock_execute(cmd_d, None, 0, env_d)
        with self.assertRaises(ValueError):
            dv2.decode_david(dv2.Case("david", "2m-both", streams=0), txt_d.replace(",60,60", ",60,59"), spec_d, 1)

        spec_u = dv2.UB_SPECS[0]
        env_u = dict(
            GLM53_QUEUE=str(dv2.IOS), GLM53_WINDOW="1", GLM53_STRICT="1",
            GLM53_UB_CQE="1", GLM53_UB_THREADS="1", GLM53_UB_CPUS="288",
        )
        cmd_u = ["numactl", "--physcpubind=288", "--membind=3", "exe", "0", "3", "512", "0", "1",
                 "0", "hal", "2m-both", "whole", "0", "0", "0"]
        txt_u = mock_execute(cmd_u, None, 0, env_u)
        with self.assertRaises(ValueError):
            dv2.decode_ub(dv2.Case("hal", "2m-both", streams=0), txt_u.replace(",8,1,8", ",8,1,7"), spec_u, 1)


if __name__ == "__main__":
    unittest.main()
