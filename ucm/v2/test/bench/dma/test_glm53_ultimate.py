# SPDX-License-Identifier: Apache-2.0
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_ultimate as ult


def mock_execute(cmd, log, timeout, env):
    engine = cmd[-6]
    mem = cmd[-5]
    mode = cmd[-4]
    streams = int(cmd[-3])
    dim = int(cmd[-2])
    rounds = int(cmd[8])
    per_block = int("GLM53_PER_BLOCK" in env)
    assert cmd[:3] == ["numactl", "--physcpubind=288", "--membind=3"]
    assert mem == "2m-both" and env["GLM53_TIMING_V4"] == "1" and env["GLM53_STRICT"] == "1"
    n_groups = 78 if mode == "layer" else 1
    per_blk_total = 512 * n_groups
    lines = [
        "host_mem=2m-both host_bytes=3535798272",
        f"v4_config mode={mode} per_block={per_block} engine={engine}",
    ]
    if engine == "david":
        queues = int(env["GLM53_DAVID_QUEUES"])
        nb_poll = int("GLM53_DAVID_NB_POLL" in env)
        assert streams == 0 and dim == 0
        lines.append(
            f"david_sdma=1 stream_id=61 sqe_type=11 rt_sq=1 retry=1 head_update=64 queues={queues} nb_poll={nb_poll}"
        )
        spec = ult.UltimateSpec("d", "d", "d", "david", mode, bool(per_block), queues)
        drains, reports, min_calls, _ = ult.expected_david_v4(spec)
        send_calls = min_calls + (12 if mode == "whole" else 0)
        wall = 80.0 if mode == "whole" else 95.0
        inner_w = 70.0 if mode == "whole" else 0.0
        wait_end = 5.0 if mode == "whole" else 90.0
        sub_w = wall - inner_w - wait_end
        sub_c = sub_w * 0.9
        wait_c = 3.0
        ev_syncs = per_blk_total if per_block else 0
        for i in range(rounds):
            lines += [
                f"queue_sample={i},0,0.45,0,{inner_w:.3f},61440,{send_calls},{drains},{reports}",
                f"david_retries={i},0",
                f"timing_v4={i},{wall:.3f},{sub_w:.3f},{inner_w + wait_end:.3f},{sub_c:.3f},{wait_c:.3f},{sub_c + wait_c:.3f},0,{drains * 10},{ev_syncs},{inner_w:.3f},2.0",
                f"sample={i},{wall:.3f},{wall - wait_end:.3f},{wait_end:.3f},{sub_c + wait_c:.3f},0,3535011840,61440,0,0,0,0,0,61440,{queues},{drains * 10},288",
            ]
        return "\n".join(lines + ["verified=david"])

    if engine == "direct":
        assert streams == 4 and dim == 32
        uploads = launches = per_blk_total if per_block else 4 * n_groups
        syncs = 0 if per_block else 4 * n_groups
        records = ev_syncs = per_blk_total if per_block else 0
        queries = per_blk_total + 100 if per_block else 0
        wall = 75.0 if not per_block else (120.0 if mode == "whole" else 420.0)
        sub_w = 1.0 if not per_block else (25.0 if mode == "whole" else 350.0)
        wait_w = wall - sub_w
        sub_c = sub_w * 0.95
        wait_c = 30.0 if not per_block else wait_w * 0.95
        for i in range(rounds):
            lines += [
                f"timing_v4={i},{wall:.3f},{sub_w:.3f},{wait_w:.3f},{sub_c:.3f},{wait_c:.3f},{sub_c + wait_c:.3f},{records},{queries},{ev_syncs},0,0",
                f"sample={i},{wall:.3f},{sub_w:.3f},{wait_w:.3f},{sub_c + wait_c:.3f},0,3535011840,61440,0,{launches},{uploads},{syncs},0,0,0,0,288",
            ]
        return "\n".join(lines + ["verified=direct"])

    assert engine == "native" and streams == 4 and dim == 0
    syncs = 0 if per_block else 4 * n_groups
    records = ev_syncs = per_blk_total if per_block else 0
    queries = per_blk_total + 200 if per_block else 0
    wall = 225.0 if not per_block else 260.0
    sub_w = wall - 1.0
    wait_w = 1.0
    sub_c = sub_w * 0.92
    wait_c = 0.8
    for i in range(rounds):
        lines += [
            f"timing_v4={i},{wall:.3f},{sub_w:.3f},{wait_w:.3f},{sub_c:.3f},{wait_c:.3f},{sub_c + wait_c:.3f},{records},{queries},{ev_syncs},0,0",
            f"sample={i},{wall:.3f},{sub_w:.3f},{wait_w:.3f},{sub_c + wait_c:.3f},0,3535011840,61440,61440,0,0,{syncs},0,0,0,0,288",
        ]
    return "\n".join(lines + ["verified=native"])


class UltimateTests(unittest.TestCase):
    def test_expected_david_v4_counts(self):
        specs = {s.name: s for s in ult.build_specs()}
        self.assertEqual(len(specs), 14)
        self.assertEqual(ult.expected_david_v4(specs["david-agg-4sq-whole"])[:2], (15, 60))
        self.assertEqual(ult.expected_david_v4(specs["david-agg-8sq-whole"])[:2], (8, 64))
        self.assertEqual(ult.expected_david_v4(specs["david-perblk-4sq-whole"])[:3], (16, 512, 512))
        self.assertEqual(ult.expected_david_v4(specs["david-agg-4sq-layer"])[:3], (78, 312, 396))
        self.assertEqual(ult.expected_david_v4(specs["david-agg-8sq-layer"])[:3], (78, 624, 624))
        self.assertEqual(ult.expected_david_v4(specs["david-perblk-4sq-layer"])[:3], (78, 39936, 39936))

    def test_full_14_case_run_and_report(self):
        with tempfile.TemporaryDirectory() as d, patch.object(ult, "build", return_value="exe"), \
                patch.object(ult, "execute", side_effect=mock_execute), patch("builtins.print"):
            runner = ult.Runner(Path(d), None)
            self.assertEqual(runner.start(), 0)
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            self.assertEqual(len(means), 14)
            self.assertEqual(len(runner.raw), 14 * 60)
            # Verify unified GB/s = total_bytes / total_wall_ms for david-agg-4sq-whole (wall=80ms)
            d4w = next(m for m in means if m["case"] == "david-agg-4sq-whole")
            self.assertAlmostEqual(float(d4w["GBps"]), 3535011840 / 80.0 / 1e6, places=4)
            report = (Path(d) / "REPORT.md").read_text()
            self.assertIn("整存取", report)
            self.assertIn("Layerwise", report)
            self.assertIn("不聚合 (StoreV2 Event)", report)
            self.assertIn("不聚合 (逐 Block CQE)", report)

    def test_david_nb_4_case_retest(self):
        with tempfile.TemporaryDirectory() as d, patch.object(ult, "build", return_value="exe") as bld, \
                patch.object(ult, "execute", side_effect=mock_execute), patch("builtins.print"):
            runner = ult.Runner(Path(d), None, david_nb_only=True)
            self.assertEqual(runner.start(), 0)
            self.assertEqual(bld.call_count, 1)  # only builds david binary
            with (Path(d) / "means.csv").open() as f:
                means = list(csv.DictReader(f))
            self.assertEqual([m["case"] for m in means], [
                "david-agg-nb-4sq-whole",
                "david-agg-nb-8sq-whole",
                "david-agg-nb-4sq-layer",
                "david-agg-nb-8sq-layer",
            ])

    def test_decode_rejects_bad_event_or_timing_sum(self):
        spec = next(s for s in ult.build_specs() if s.name == "kernel-perblk-4s-layer")
        cmd = ["numactl", "--physcpubind=288", "--membind=3", "exe", "0", "3", "512", "0", "1",
               "0", "direct", "2m-both", "layer", "4", "32", "0"]
        env = dict(GLM53_TIMING_V4="1", GLM53_STRICT="1", GLM53_PER_BLOCK="1")
        txt = mock_execute(cmd, None, 0, env)
        with self.assertRaises(ValueError):
            ult.decode_v4(spec, txt.replace(",39936,40036,39936", ",39935,40036,39936"), 1)
        with self.assertRaises(ValueError):
            ult.decode_v4(spec, txt.replace("420.000,350.000,70.000", "420.000,360.000,70.000"), 1)


if __name__ == "__main__":
    unittest.main()
