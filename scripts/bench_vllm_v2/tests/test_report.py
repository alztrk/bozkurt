"""Rapor semasi, markdown ciktisi ve native eval karsilastirmasinin testleri."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import v2path  # noqa: F401 - sys.path kurulumu
import scoring as S
from client import VLLMClient
from fake_vllm_server import FakeVLLMServer
from run_bench import build_report, native_eval_section, render_markdown


def make_categories():
    return {
        "language_modeling": S.finalize_category(
            "language_modeling", 80.0, 20, 0.0,
            {"per_lang": {"tr": {"bpb": 3.2}, "en": {"bpb": 1.4}}, "ci95_score": [70, 88]}),
        "grammar": S.finalize_category(
            "grammar", 55.0, 15, 50.0, {"accuracy": 0.55, "ci95_score": [50, 60]},
            items=[{"good": "a", "bad": "b", "margin": 0.01}], n=1),
        "generation": S.finalize_category(
            "generation", 30.0, 10, None, {"ci95_score": [20, 40]},
            items=[{"lang": "tr", "prompt": "p", "generated": "g", "prompt_score": 30,
                    "repeat4": 0.5, "distinct2": 0.6, "entropy_norm": 0.7}], n=1),
    }


class ReportTests(unittest.TestCase):
    def test_build_validate_render(self):
        with FakeVLLMServer() as server:
            client = VLLMClient(server.url, "bozkurt-50m", timeout=10)
            args = Namespace(model="bozkurt-50m", base_url=server.url,
                             checkpoint="ckpt.pt", step=123, vocab=Path("v.vocab"),
                             seed=0, repeat=2, bootstrap=100, timing=1.0)
            report = build_report(make_categories(), client, args,
                                  stability={"runs": 2, "noise_floor": 0.5,
                                             "per_category": {
                                                 "grammar": {"scores": [55, 55.5],
                                                             "spread": 0.5}}},
                                  throughput={"requests": 3, "prompt_tokens": 10,
                                              "completion_tokens": 2,
                                              "request_seconds": 1.0,
                                              "prompt_tokens_per_s": 10.0,
                                              "completion_tokens_per_s": 2.0,
                                              "latency_p50_s": 0.3,
                                              "latency_p95_s": 0.5,
                                              "retries": 0},
                                  server_metrics={"metrics_available": False},
                                  errors=[], native_eval=None)
        errors = S.validate_report(report)
        self.assertEqual(errors, [], errors)
        markdown = render_markdown(report)
        for section in ("# Bozkurt vLLM benchmark v2 raporu", "## Ozet",
                        "## Tekrar kosusu / gurultu tabani", "## Throughput",
                        "## Kategori ayrintilari", "## Sinirlamalar"):
            self.assertIn(section, markdown)
        self.assertEqual(report["total_score"], report["total"]["raw"])

    def test_validate_catches_errors(self):
        broken = {
            "schema_version": "eski",
            "meta": {"model": "x"},
            "categories": {"a": {"name": "b", "score": 150, "chance": 120,
                                 "normalized": 2, "metrics": [], "weight": 0}},
            "total": {"raw": -5, "normalized": 3},
            "weights": {},
        }
        errors = S.validate_report(broken)
        self.assertGreaterEqual(len(errors), 8)
        joined = "\n".join(errors)
        for expected in ("schema_version", "meta.base_url", "score", "chance",
                         "normalized", "metrics", "weight", "total.raw", "weights"):
            self.assertIn(expected, joined)

    def test_native_eval_section(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "eval.json"
            path.write_text(json.dumps({
                "checkpoint": "ckpt.pt", "step": 61035,
                "bpb": {"tr/general": 3.0, "tr/history": 4.0, "en/general": 1.5},
                "grammar": {"accuracy": 0.5},
            }), encoding="utf-8")
            section = native_eval_section(path, make_categories())
        self.assertEqual(section["native_bpb"], {"tr": 3.5, "en": 1.5})
        self.assertEqual(section["v2_bpb"], {"tr": 3.2, "en": 1.4})
        self.assertEqual(section["delta_v2_minus_native"], {"tr": -0.3, "en": -0.1})
        self.assertTrue(section["language_order_consistent"])  # iki tarafta da en:tr
        self.assertEqual(section["native_grammar_accuracy"], 0.5)
        self.assertEqual(section["v2_grammar_accuracy"], 0.55)

    def test_native_eval_missing_file(self):
        section = native_eval_section(Path("yok-boyle-dosya.json"), {})
        self.assertIn("error", section)


if __name__ == "__main__":
    unittest.main()
