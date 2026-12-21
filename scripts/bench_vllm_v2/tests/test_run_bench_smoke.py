"""Uctan uca smoke: sahte vLLM sunucusuyla tam benchmark (GPU yok, CPU).

Gercek sozluk (yalnizca saf Python Vocab) yuklenir; HTTP katmani sahte sunucu
tarafindan taklit edilir. Boylece orkestrasyon, puanlama, GA, tekrar kosusu,
throughput, sema dogrulamasi ve markdown ciktisi tek testte dogrulanir.
"""

import json
import tempfile
import unittest
from pathlib import Path

import v2path
import scoring as S
from fake_vllm_server import FakeVLLMServer
from run_bench import main as run_main
from run_bench import run_categories


class EndToEndSmokeTest(unittest.TestCase):
    @unittest.skipUnless(v2path.VOCAB.exists(), "sozluk dosyasi bulunamadi")
    def test_full_bench_against_fake_server(self):
        with FakeVLLMServer() as server, tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "run"
            exit_code = run_main([
                "--base-url", server.url,
                "--model", "bozkurt-50m",
                "--vocab", str(v2path.VOCAB),
                "--checkpoint", "mid-step001500.pt",
                "--out", str(out),
                "--repeat", "2",
                "--bootstrap", "100",
                "--context-lengths", "128", "256",
                "--retry-backoff", "0",
                "--timeout", "10",
            ])
            self.assertEqual(exit_code, 0)
            report_path = out / "bench.json"
            markdown_path = out / "bench.md"
            self.assertTrue(report_path.exists())
            self.assertTrue(markdown_path.exists())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue((out / "partial.json").exists())
            self.assertEqual(S.validate_report(report), [])
            self.assertEqual(report["meta"]["step"], 1500)
            expected = {"language_modeling", "grammar", "knowledge", "math", "logic",
                        "code", "generation", "context", "instruction_format"}
            self.assertEqual(set(report["categories"]), expected)
            self.assertEqual(report["errors"], [])
            self.assertIsNotNone(report["repeat_stability"])
            self.assertEqual(report["repeat_stability"]["runs"], 2)
            self.assertTrue(0 <= report["total"]["raw"] <= 100)
            self.assertGreater(report["throughput"]["requests"], 0)
            self.assertGreater(report["throughput"]["prompt_tokens"], 0)
            # Sahte sunucu sayaclari artiyor: sunucu tarafi throughput hesaplanir.
            self.assertTrue(report["vllm_metrics"]["metrics_available"])
            self.assertGreater(report["vllm_metrics"]["prompt_tokens_per_s"], 0)
            context = report["categories"]["context"]
            self.assertEqual(sorted(int(k) for k in context["metrics"]["per_length"]),
                             [128, 256])
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertIn("## Throughput", markdown)
            self.assertIn("## Tekrar kosusu / gurultu tabani", markdown)


class CategoryRecoveryTest(unittest.TestCase):
    def test_error_is_recorded_and_others_continue(self):
        def good():
            return S.finalize_category("good", 50.0, 1, 25.0, {})

        def bad():
            raise RuntimeError("kasitli hata")

        categories, errors = run_categories({"good": good, "bad": bad},
                                            ["bad", "good"])
        self.assertEqual(list(categories), ["good"])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["category"], "bad")
        self.assertIn("kasitli hata", errors[0]["error"])

    def test_fail_fast_stops(self):
        def bad():
            raise RuntimeError("dur")

        categories, errors = run_categories({"bad": bad, "good": lambda: None},
                                            ["bad", "good"], fail_fast=True)
        self.assertEqual(categories, {})
        self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
