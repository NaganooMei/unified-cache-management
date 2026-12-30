"""Offline invariants for the A5 sweep. No torch, CANN or NPU required."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_glm53_sweep as sweep


class SweepTests(unittest.TestCase):
    def test_grid_and_memory(self):
        cases = sweep.matrix([s for s in sweep.SUITES if s != "shared"])
        self.assertEqual(len(cases), len({c.name for c in cases}))
        self.assertEqual(len(cases), 51)
        for mode in ("whole", "layer"):
            for streams in (1, 4):
                for d in sweep.DIMS:
                    self.assertIn(sweep.direct(mode=mode, streams=streams, dim=d), cases)
        for c in cases:
            if c.engine == "direct":
                self.assertFalse(c.mem.endswith("-pin"))
                self.assertIn(c.buffers, (1, 2))
                self.assertIn(c.tile, (32, 64))

    def test_shared(self):
        cases = sweep.matrix(["shared"])
        self.assertEqual(len(cases), 27)
        for mem in sweep.BACKENDS:
            engines = {c.engine for c in cases if c.mem == mem}
            expected = {"native", "hal", "david"}
            if not mem.endswith("-pin"):
                expected.add("direct")
            self.assertEqual(engines, expected)
        self.assertTrue(all(c.mode == "whole" for c in cases))
        self.assertEqual([c for c in cases if c.mem == "malloc"], [sweep.Case("native", "malloc")])

    def test_david_submission_evidence(self):
        c = sweep.Case("david", "fabric", streams=0)
        s = ("david_sdma=1 stream_id=7 sqe_type=11\nverified=david\n"
             "sample=0,120,100,20,99,0,3535011840,61440,0,0,0,0,0,61440,1,80,288")
        sweep.parse(c, s, 512, 1, 288)
        for bad in [s.replace("david_sdma=1", "david_sdma=0"),
                    s.replace("61440,1,80", "1,1,80"), s.replace("1,80,288", "1,0,288")]:
            with self.assertRaises(ValueError):
                sweep.parse(c, bad, 512, 1, 288)

    def test_both_functional_checks_required(self):
        probes = [dict(mem=m, test=t, status="failed" if t == "odirect" and m == "fabric" else "ok")
                  for m in sweep.BACKENDS for t in ("ipc", "odirect")]
        with tempfile.TemporaryDirectory() as d:
            sweep.report(Path(d), sweep.matrix(["shared"]), [], 3, probes)
            report = (Path(d) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("|fabric|ok|failed|否|", report)
            self.assertIn("|4k-pin|ok|ok|是|", report)

    def test_layer_counts(self):
        c = sweep.direct(mode="layer")
        s = ("verified=direct\nsample=0,125,45,80,40,0,3535011840,61440,0,312,312,312,0,0,0,0,288")
        rows = sweep.parse(c, s, 512, 1, 288)
        self.assertAlmostEqual(sweep.summarize(rows)["GBps"], 28.28009472)
        for bad in [s.replace("verified", "failed"), s.replace("312", "4"),
                    s.replace("61440", "61441"), s.replace("288", "289"),
                    s.replace("125", "nan")]:
            with self.assertRaises(ValueError):
                sweep.parse(c, bad, 512, 1, 288)

    def test_no_hal_fallback(self):
        c = sweep.Case("hal", streams=0)
        s = "verified=hal\nsample=0,120,100,20,99,0,6904320,120,0,0,0,0,3,3,3,12,288"
        sweep.parse(c, s, 1, 1, 288)
        with self.assertRaises(ValueError):
            sweep.parse(c, s.replace("3,3,3,12", "3,0,3,12"), 1, 1, 288)

    def test_partial_case_not_ranked(self):
        c = sweep.Case("native")
        row = dict(case=c.name, repeat=0, GBps=10)
        with tempfile.TemporaryDirectory() as d:
            sweep.report(Path(d), [c], [row], 3)
            self.assertFalse((Path(d) / "means.csv").exists())


if __name__ == "__main__":
    unittest.main()
