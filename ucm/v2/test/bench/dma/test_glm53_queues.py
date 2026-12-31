# SPDX-License-Identifier: Apache-2.0
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_queues as q


def mock_execute(cmd, log, timeout, env):
    size, engine = int(env["GLM53_QUEUE"]), cmd[-6]
    assert cmd[:3] == ["numactl", "--physcpubind=288", "--membind=3"]
    assert cmd[4:7] == ["0", "3", "512"] and cmd[-5:] == ["2m-both", "whole", "0", "0", "0"]
    assert env["GLM53_STRICT"] == env["GLM53_WINDOW"] == "1"
    cqe = int("GLM53_CQE" in env)
    lines = [f"queue_probe={size}", "host_mem=2m-both host_bytes=3535798272",
             f"window=1 strict=1 trace={int('GLM53_TRACE' in env)}"]
    if "GLM53_PREFIX" in env:
        n = int(env["GLM53_PREFIX"])
        drains = 1 + int(n > 1024)
        return "\n".join(lines + [f"prefix_verified={n} calls={n} drains={drains} reports={cqe * drains}"])
    if engine == "david":
        lines.append("david_sdma=1 stream_id=2 sqe_type=11")
        conv, sends, queues, drains, calls = 0, q.IOS, 1, 60, q.IOS // size
    else:
        conv, sends, queues, drains, calls = 32, 8, 8, q.IOS // size, 8
    for i in range(int(cmd[8])):
        lines += [f"queue_sample={i},0,2,0,1,61440,{calls},{drains},{cqe * drains}",
                  f"sample={i},100,90,10,88,0,3535011840,61440,0,0,0,0,{conv},{sends},{queues},60,288"]
    return "\n".join(lines + [f"verified={engine}"])


class QueueTests(unittest.TestCase):
    def test_full_plan_and_gate(self):
        for fail in ("none", "plain", "both"):
            def fake(cmd, log, timeout, env):
                if env.get("GLM53_PREFIX") == "2048" and (
                    fail == "both" or (fail == "plain" and "GLM53_CQE" not in env)
                ):
                    raise RuntimeError("timeout")
                return mock_execute(cmd, log, timeout, env)

            with tempfile.TemporaryDirectory() as d, patch.object(q, "build", return_value="exe"), \
                    patch.object(q, "execute", side_effect=fake), patch("builtins.print"):
                runner = q.Runner(Path(d), None)
                self.assertEqual(runner.start(), 0 if fail == "none" else 2)
                self.assertEqual(sum(x["phase"].startswith("prefix") for x in runner.status), 8)
                with (Path(d) / "means.csv").open() as f:
                    means = list(csv.DictReader(f))
                self.assertEqual(len(means), 5 if fail == "both" else 8)
                self.assertEqual(len(runner.raw), len(means) * 60)
                self.assertEqual([float(m["drains"]) for m in means[:5]], [512, 128, 32, 8, 1])
                if fail != "both":
                    self.assertEqual([float(m["sq_send"]) for m in means[5:]], [61440, 960, 240])
                    self.assertEqual(means[-1]["case"], "david-256-cqe" + str(int(fail == "plain")))

    def test_reject_wrong_counts_or_timings(self):
        env = dict(GLM53_QUEUE="120", GLM53_WINDOW="1", GLM53_STRICT="1")
        cmd = ["numactl", "--physcpubind=288", "--membind=3", "exe", "0", "3", "512", "0", "1",
               "0", "hal", "2m-both", "whole", "0", "0", "0"]
        text = mock_execute(cmd, None, 0, env)
        for bad in (text.replace(",512,0", ",511,0"), text.replace(",2,0,1,", ",200,0,1,"),
                    text.replace("verified=hal", "verified=native")):
            with self.assertRaises(ValueError):
                q.decode(q.Case("hal", "2m-both", streams=0), bad, 120, False, 1)
        with self.assertRaises(ValueError):
            q.check_prefix("prefix_verified=2049 calls=2049 drains=3 reports=3", 2049, True)

    def test_partial_not_averaged(self):
        self.assertEqual(q.aggregate([dict(case="ub-120", repeat=i, GBps=5) for i in range(2)]), [])


if __name__ == "__main__":
    unittest.main()
