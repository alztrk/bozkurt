"""Checkpoint ozet aracinin testleri: v1/v2 semalari, tekrar kosulari, regresyon."""

import json
import tempfile
import unittest
from pathlib import Path

import v2path  # noqa: F401 - sys.path kurulumu
import summarize_checkpoints as SC


def write_run(root: Path, relative: str, *, step, total, categories,
              generated_at="2026-01-01T00:00:00", noise_floor=None,
              checkpoint="ckpt.pt", model="bozkurt-50m", schema="bench_vllm_v2.1"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "meta": {"checkpoint": checkpoint, "step": step, "generated_at": generated_at,
                 "model": model},
        "categories": {name: {"name": name, "score": score}
                       for name, score in categories.items()},
        "total_score": total,
    }
    if schema:
        report["schema_version"] = schema
        report["total"] = {"raw": total, "normalized": None}
    if noise_floor is not None:
        report["repeat_stability"] = {
            "noise_floor": noise_floor,
            "per_category": {name: {"spread": noise_floor}
                             for name in categories},
        }
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


class SummaryTests(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "bench_vllm/mid-step001000/bench-50m.json",
                      step=None, total=45.0,
                      categories={"grammar": 50.0, "knowledge": 40.0},
                      generated_at="2026-01-01", checkpoint="mid-step001000.pt")
            write_run(root, "bench_vllm_v2/mid-step002000/bench.json",
                      step=2000, total=44.0,
                      categories={"grammar": 52.0, "knowledge": 30.0},
                      generated_at="2026-01-02", noise_floor=0.5)
            # Ayni checkpoint'in ikinci kosusu (tekrar): temsili en yeni olan.
            write_run(root, "bench_vllm_v2/mid-step002000b/bench.json",
                      step=2000, total=45.0,
                      categories={"grammar": 53.0, "knowledge": 32.0},
                      generated_at="2026-01-03", noise_floor=0.5)
            records = SC.load_runs(root)
            self.assertEqual(len(records), 3)
            rows = SC.collapse_runs(records)
            self.assertEqual(len(rows), 2)
            second = rows[1]
            self.assertEqual(second["step"], 2000)
            self.assertEqual(second["runs_at_checkpoint"], 2)
            self.assertEqual(second["repeat_spread"]["knowledge"], 2.0)
            regressions = SC.find_regressions(rows, threshold=2.0)
            flagged = {(r["step"], r["category"]) for r in regressions}
            self.assertIn((2000, "knowledge"), flagged)
            self.assertNotIn((2000, "grammar"), flagged)
            table = SC.render_table(rows, regressions)
            self.assertIn("(-8.0)", table)
            self.assertIn("| Adim | Toplam |", table)
            trend = SC.render_trend(rows)
            self.assertIn("knowledge", trend)

    def test_step_parsing(self):
        self.assertEqual(SC.step_from_text("mid-step001500"), 1500)
        self.assertEqual(SC.step_from_text("50m_pretrain-step061035.pt"), 61035)
        self.assertIsNone(SC.step_from_text("benchi"))

    def test_noise_threshold_raises_bar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "a/bench.json", step=1, total=50.0,
                      categories={"grammar": 50.0}, generated_at="2026-01-01")
            write_run(root, "b/bench.json", step=2, total=47.0,
                      categories={"grammar": 47.0}, generated_at="2026-01-02",
                      noise_floor=5.0)
            rows = SC.collapse_runs(SC.load_runs(root))
            # Gurultu tabani (5) esikten (2) buyuk: -3 dususu regresyon sayilmaz.
            self.assertEqual(SC.find_regressions(rows, threshold=2.0), [])
            rows[1]["noise_floor"] = None
            self.assertEqual(len(SC.find_regressions(rows, threshold=2.0)), 1)

    def test_ignores_broken_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "bench-broken.json").write_text("{bozuk", encoding="utf-8")
            (root / "bench-other.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
            self.assertEqual(SC.load_runs(root), [])


if __name__ == "__main__":
    unittest.main()
