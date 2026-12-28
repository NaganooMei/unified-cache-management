"""CPU-only tests. Run python3 test_glm53_timeline.py from this directory."""

import csv
import tempfile
import unittest
from pathlib import Path

from glm53_timeline import analyze, overlap


class TimelineTest(unittest.TestCase):
    def trace(self, pairs):
        # Each tuple describes H2D start/end and scatter start/end in microseconds.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "block",
                        "lane",
                        "worker",
                        "stage",
                        "device_start_us",
                        "device_end_us",
                        "cpu_start_ns",
                        "cpu_end_ns",
                    ]
                )
                for b, (a, e, s, d) in enumerate(pairs):
                    for stage, start, end in (("h2d", a, e), ("scatter", s, d)):
                        w.writerow(
                            [
                                b,
                                b % 4,
                                b % 2,
                                stage,
                                start,
                                end,
                                70000 + b * 100,
                                70001 + b * 100,
                            ]
                        )
            row = dict(blocks=len(pairs), threads=2, case="test", total_p50_ms=1)
            return analyze(path, row, 1)["stats"]

    def test_union_does_not_double_count_lanes(self):
        self.assertEqual(overlap([(0, 12), (3, 15)], [(8, 16), (10, 18)]), 7)
        self.assertEqual(overlap([(0, 10)], [(10, 11)]), 0)

    def test_cross_lane_only(self):
        s = self.trace([(10, 20, 20, 30), (20, 30, 30, 40)] * 2)
        self.assertEqual(s["global_h2d_covered_pct"], 50)
        self.assertEqual(s["lane_h2d_covered_pct"], 0)
        self.assertEqual(s["intersect_ms"], 0.01)

    def test_ping_pong(self):
        s = self.trace([(10, 20, 20, 30)] * 4 + [(20, 30, 30, 40)] * 4)
        self.assertEqual(s["global_h2d_covered_pct"], 50)
        self.assertEqual(s["lane_h2d_covered_pct"], 50)
        self.assertEqual(s["outside_windows_ms"], 0)

    def test_reject_unordered_or_reused_buffer(self):
        with self.assertRaisesRegex(ValueError, "scatter before"):
            self.trace([(10, 20, 19, 30)] * 4)
        with self.assertRaisesRegex(ValueError, "early staging slot reuse"):
            self.trace(
                [(10, 20, 20, 40)] * 4 + [(20, 30, 40, 50)] * 4 + [(30, 40, 50, 60)] * 4
            )


if __name__ == "__main__":
    unittest.main()
