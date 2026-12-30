# SPDX-License-Identifier: Apache-2.0
import argparse
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_followup as f
from run_suzhou22_matrix import temporary_pool


class MatrixTests(unittest.TestCase):
    def test_whole_only(self):
        cases = f.matrix()
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({(t.case.mem, t.case.engine) for t in cases}), 12)
        for t in cases:
            self.assertEqual(t.case.mode, "whole")
            self.assertEqual(t.case.streams, 0 if t.window else 4)
            self.assertEqual(t.window, t.case.engine in ("hal", "david"))
            self.assertIn(t.case.mem, ("4k-both", "2m-both", "fabric"))

    def test_results_and_unavailable_memory(self):
        for pages, count in [(2048, 36), (0, 24)]:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                args = argparse.Namespace(io_dir=out, device=0, peer_device=1, numa_node=3, suite=["matrix"])
                runner = f.Runner(args, None, out)
                seen = []

                def run(t, blocks, rep=-1):
                    if rep >= 0:
                        self.assertEqual(blocks, 512)
                        self.assertEqual(t.peer, -1)
                        seen.append((t.name, rep))
                        runner.summary.append(
                            dict(
                                case=t.name,
                                repeat=rep,
                                GBps=10,
                                wall_p50_ms=1,
                                wall_p95_ms=2,
                                submit_p50_ms=1,
                                wait_p50_ms=0,
                                cpu_p50_ms=1,
                            )
                        )
                    elif t.peer >= 0:
                        self.assertEqual(blocks, 1)
                        runner.status.append(
                            dict(
                                case=t.name,
                                phase="probe",
                                blocks=1,
                                repeat=-1,
                                status="ok",
                                log="",
                                reason="",
                            )
                        )
                    return True

                with (
                    patch.object(f, "huge_available", return_value=(pages, "fake")),
                    patch.object(runner, "page_checks"),
                    patch.object(runner, "run", run),
                ):
                    self.assertEqual(runner.start(), 0 if pages else 3)
                self.assertEqual(len(seen), count)
                self.assertEqual(len(set(seen)), count)
                with (out / "matrix.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[0]["cross_card"], "通过")
                self.assertEqual(rows[1]["direct"], "10.000" if pages else "跳过")
                self.assertEqual(rows[2]["DPC"], "未完成")

    def test_restore_after_failure_or_partial_reservation(self):
        for old, free, expected, actual in [
            (0, 0, 2048, 2048),
            (1000, 100, 2948, 2000),
            (4096, 3000, None, 4096),
        ]:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                nr = root / "nr_hugepages"
                nr.write_text(str(old))
                (root / "free_hugepages").write_text(str(free))
                changes = []

                def write(path, value):
                    changes.append(value)
                    path.write_text(str(actual if len(changes) == 1 else value))

                with self.assertRaisesRegex(RuntimeError, "failed test"):
                    with temporary_pool(root, write):
                        self.assertEqual(int(nr.read_text()), actual)
                        raise RuntimeError("failed test")
                self.assertEqual(int(nr.read_text()), old)
                self.assertEqual(changes, [expected, old] if expected else [])

    def test_concurrent_resize_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            nr = root / "nr_hugepages"
            nr.write_text("0")
            (root / "free_hugepages").write_text("0")
            with self.assertRaisesRegex(RuntimeError, "changed externally"):
                with temporary_pool(root):
                    nr.write_text("3072")
            self.assertEqual(nr.read_text(), "3072")


if __name__ == "__main__":
    unittest.main()
