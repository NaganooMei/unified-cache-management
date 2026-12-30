# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_followup as f


class FollowupTests(unittest.TestCase):
    def test_layer_distribution(self):
        text = "\n".join(f"layer_ms=0,{i},{3 if i < 2 or (i-2)%4 == 0 else 1},0.5" for i in range(78))
        data = f.layer_rows(text, [dict(wall_ms=39)])
        self.assertEqual(sum(x["ios_per_block"] for x in data), 120)
        for bad in [text[:-18], text.replace(",3,0.5", ",1,0.5"), text.replace("0.5", "nan")]:
            with self.assertRaises(ValueError):
                f.layer_rows(bad, [dict(wall_ms=39)])

    def test_chain_requires_both_epochs(self):
        log = (
            "peer_device_addr_ready=1\nrelease_done owner=0\nrelease_done owner=1\n"
            "owner_dump_verified=0\nowner_dump_verified=1\nverified_peer=chain\n"
            + "owner_dpc_verified=1\n" * 4
            + "verified=direct\n" * 2
        )
        f.peer_verified(log, "chain")
        for line in set(log.splitlines()):
            with self.assertRaises(ValueError):
                f.peer_verified(log.replace(line, "missing", 1), "chain")

    def test_cgroup_can_limit_available_hugepages(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            node = root / "sys/devices/system/node/node3/hugepages/hugepages-2048kB"
            node.mkdir(parents=True)
            (node / "free_hugepages").write_text("2000")
            self.assertEqual(f.huge_available(3, root)[0], 2000)
            cg = root / "sys/fs/cgroup"
            cg.mkdir(parents=True)
            (cg / "hugetlb.2MB.max").write_text(str(1686 << 21))
            (cg / "hugetlb.2MB.current").write_text(str(1 << 21))
            self.assertEqual(f.huge_available(3, root)[0], f.HUGE_PAGES - 1)
            self.assertEqual(f.huge_available(2, root)[0], 0)

    def test_probe_boundary(self):
        seen = []
        self.assertFalse(f.probe_sizes("hal", lambda n: seen.append(n) or n < 41))
        self.assertTrue({1, 40, 41, 512}.issubset(seen))
        self.assertTrue(f.probe_sizes("david", lambda n: True))

    def test_failed_probe_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(io_dir=Path(d))
            runner = f.Runner(args, None, Path(d))
            runner.dpc = True
            runs = []

            def run(t, n):
                runs.append(t.test)
                return t.test != "write"

            with patch.object(runner, "run", run):
                trials = runner.ipc(["fabric"], [1])
            self.assertEqual([t.test for t in trials], ["d2d", "direct"])
            self.assertNotIn("chain", runs)
            self.assertEqual(runner.status[-1]["status"], "skipped")

    def test_full_schedule_and_skip(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            args = argparse.Namespace(io_dir=out, device=0, peer_device=1, numa_node=3, suite=f.PLANS)
            runner = f.Runner(args, None, out)
            runner.dpc = True
            seen = []

            def run(trial, blocks, repeat=-1):
                seen.append((trial.name, blocks, repeat))
                return True

            with (
                patch.object(runner, "run", run),
                patch.object(runner, "page_checks") as checks,
                patch.object(f, "huge_available", return_value=(1686, "test")),
            ):
                self.assertEqual(runner.start(), 0)
                checks.assert_called_once()
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(sum(r >= 0 for _, _, r in seen), 3 * (3 + 14 + 4 + 4))
            for name in ("ipc-local-dev1-direct", "ipc-fabric-dev0-d2d", "ipc-4k-map-dev1-d2d"):
                self.assertIn((name, 512, 2), seen)
            self.assertIn(("ipc-fabric-dev1-write", 512, -1), seen)
            args.suite = ("pages",)
            runner = f.Runner(args, None, out)
            with (
                patch.object(f, "huge_available", return_value=(0, "empty")),
                patch.object(runner, "run") as run,
            ):
                self.assertEqual(runner.start(), 3)
                run.assert_not_called()

    def test_full_layer_report_and_partial_repeats(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a = argparse.Namespace(io_dir=out, device=0, cpu=288, numa_node=3)
            runner = f.Runner(a, None, out)
            trial = f.Trial(f.direct("4k-map", "layer"))
            log = "verified=direct\n"
            for i in range(20):
                log += f"sample={i},78,34,44,40,0,3535011840,61440,0,312,312,312,0,0,0,0,288\n"
                for j in range(78):
                    log += f"layer_ms={i},{j},{3 if j < 2 or (j-2)%4 == 0 else 1},1\n"
            with (
                patch.object(f, "build", return_value=out / "exe"),
                patch.object(f, "execute", return_value=log),
            ):
                for r in range(3):
                    self.assertTrue(runner.run(trial, 512, r))
                    self.assertEqual((out / "means.csv").exists(), r == 2)
            self.assertEqual(len(runner.layers), 4680)
            self.assertEqual(len(runner.raw), 60)
            self.assertIn(trial.name, (out / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
