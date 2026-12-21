"""Puanlama, guven araligi ve metrik fonksiyonlarinin birim testleri."""

import math
import unittest

import v2path  # noqa: F401 - sys.path kurulumu
import scoring as S


class BasicScoreTests(unittest.TestCase):
    def test_bpb_score(self):
        self.assertAlmostEqual(S.bpb_score(8.0), 0.0)
        self.assertAlmostEqual(S.bpb_score(1.5), 100.0)
        self.assertAlmostEqual(S.bpb_score(10.0), 0.0)   # kirpilir
        self.assertAlmostEqual(S.bpb_score(0.5), 100.0)  # kirpilir
        values = [S.bpb_score(b) for b in (7.0, 5.0, 3.0, 2.0)]
        self.assertEqual(values, sorted(values))
        midpoint = S.bpb_score((8.0 + 1.5) / 2)
        self.assertAlmostEqual(midpoint, 50.0)

    def test_normalize_score(self):
        self.assertEqual(S.normalize_score(50, 50), 0.0)
        self.assertEqual(S.normalize_score(100, 50), 1.0)
        self.assertEqual(S.normalize_score(0, 50), 0.0)    # kirpilir
        self.assertEqual(S.normalize_score(75, 50), 0.5)
        self.assertEqual(S.normalize_score(25, 25), 0.0)
        self.assertIsNone(S.normalize_score(50, None))
        self.assertIsNone(S.normalize_score(50, 100))


class BootstrapTests(unittest.TestCase):
    def test_mean_ci_deterministic_and_brackets_mean(self):
        values = [0, 1, 1, 1, 0, 1, 0, 1, 1, 1]
        first = S.bootstrap_mean_ci(values, n_boot=400, seed=7)
        second = S.bootstrap_mean_ci(values, n_boot=400, seed=7)
        self.assertEqual(first, second)  # ayni tohum -> ayni sonuc
        other = S.bootstrap_mean_ci(values, n_boot=400, seed=8)
        self.assertNotEqual(first, other)
        mean = sum(values) / len(values)
        self.assertLessEqual(first[0], mean)
        self.assertGreaterEqual(first[1], mean)

    def test_mean_ci_degenerate(self):
        self.assertEqual(S.bootstrap_mean_ci([5.0, 5.0, 5.0], n_boot=50), [5.0, 5.0])
        self.assertIsNone(S.bootstrap_mean_ci([]))

    def test_ratio_ci(self):
        bits = [10.0, 20.0, 30.0, 40.0]
        nbytes = [5.0, 10.0, 15.0, 20.0]
        ci = S.bootstrap_ratio_ci(bits, nbytes, n_boot=300, seed=1)
        self.assertIsNotNone(ci)
        self.assertLessEqual(ci[0], 2.0)
        self.assertGreaterEqual(ci[1], 2.0)
        self.assertEqual(ci, S.bootstrap_ratio_ci(bits, nbytes, n_boot=300, seed=1))
        self.assertIsNone(S.bootstrap_ratio_ci([], []))

    def test_wilson(self):
        low = S.wilson_interval(0, 10)
        self.assertEqual(low[0], 0.0)
        self.assertLess(low[1], 0.3)
        high = S.wilson_interval(10, 10)
        self.assertEqual(high[1], 1.0)
        self.assertGreater(high[0], 0.7)
        middle = S.wilson_interval(5, 10)
        self.assertLess(middle[0], 0.5)
        self.assertGreater(middle[1], 0.5)
        self.assertIsNone(S.wilson_interval(0, 0))


class EntropyAndRepeatTests(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(S.token_entropy([1, 2, 3, 4] * 4), 2.0)
        self.assertEqual(S.token_entropy([7, 7, 7]), 0.0)
        self.assertEqual(S.token_entropy([]), 0.0)
        norm = S.normalized_entropy([1, 2, 3, 4] * 4)
        self.assertTrue(0.0 <= norm <= 1.0)
        self.assertEqual(S.normalized_entropy([7]), 0.0)

    def test_distinct_and_repeat(self):
        ids = [1, 2, 1, 2, 1, 2]
        self.assertAlmostEqual(S.distinct_n(ids, 1), 2 / 6)
        self.assertAlmostEqual(S.repeat_n(ids, 4), 1 / 3)  # 3 dortgramden 2 benzersiz
        self.assertEqual(S.repeat_n([1, 2, 3], 4), 0.0)
        self.assertEqual(S.max_ngram_count([1, 2, 1, 2, 1, 2], 4), 2)

    def test_compression_ratio(self):
        repetitive = S.compression_ratio("abc abc abc abc abc abc abc abc")
        varied = S.compression_ratio(
            "Bozkurt, daglarin arasinda kurulmus kucuk bir kasabadir; "
            "insanlar sabah erkenden kalkar ve islerine gider.")
        self.assertLess(repetitive, varied)
        self.assertEqual(S.compression_ratio(""), 0.0)


class TurkishSuffixTests(unittest.TestCase):
    def test_harmony_detection(self):
        ok = S.tr_suffix_stats("Çocuklar bahçede oynuyor ve evde uyuyor.")
        self.assertGreater(ok["checked"], 0)
        self.assertEqual(ok["violations"], 0, ok)

        bad = S.tr_suffix_stats("Evlar çok güzeldi; okulden erken çıktım.")
        self.assertGreater(bad["violations"], 0, bad)
        self.assertGreater(bad["rate"], 0)

    def test_rates_and_examples(self):
        stats = S.tr_suffix_stats("masade kitap duruyor")
        self.assertEqual(stats["checked"], 1)
        self.assertEqual(stats["examples"], ["masade"])
        empty = S.tr_suffix_stats("12345 !!!")
        self.assertIsNone(empty["rate"])

    def test_four_way_dir(self):
        self.assertEqual(S.tr_suffix_stats("güzeldir")["violations"], 0)
        self.assertEqual(S.tr_suffix_stats("okuldadır")["violations"], 0)
        self.assertEqual(S.tr_suffix_stats("evdedır")["violations"], 1)
        self.assertEqual(S.tr_suffix_stats("okuldadir")["violations"], 1)

    def test_char_ratio(self):
        self.assertIsNone(S.tr_char_ratio("12345"))
        high = S.tr_char_ratio("çğıöşü çğıöşü")
        low = S.tr_char_ratio("abcde abcde")
        self.assertGreater(high, low)


class GenerationMetricsTests(unittest.TestCase):
    def test_metrics_keys_and_empty(self):
        metrics = S.generation_metrics([1, 2, 3, 1, 2, 3], "deneme")
        for key in ("distinct1", "distinct2", "repeat4", "entropy_bits",
                    "entropy_norm", "compression_ratio", "tr_suffix", "empty"):
            self.assertIn(key, metrics)
        empty = S.generation_metrics([], "")
        self.assertTrue(empty["empty"])
        self.assertEqual(S.generation_prompt_score(empty), 0.0)

    def test_prompt_score_range(self):
        good = S.generation_metrics([1, 2, 3, 4, 5, 6], "güzel bir metin")
        self.assertGreater(S.generation_prompt_score(good), 0)
        self.assertLessEqual(S.generation_prompt_score(good), 100)


class ThroughputTests(unittest.TestCase):
    def test_summary(self):
        stats = [
            {"prompt_tokens": 100, "completion_tokens": 10, "seconds": 1.0, "retries": 0},
            {"prompt_tokens": 200, "completion_tokens": 20, "seconds": 3.0, "retries": 1},
        ]
        summary = S.throughput_summary(stats)
        self.assertEqual(summary["requests"], 2)
        self.assertEqual(summary["retries"], 1)
        self.assertEqual(summary["prompt_tokens"], 300)
        self.assertAlmostEqual(summary["prompt_tokens_per_s"], 75.0)
        self.assertAlmostEqual(summary["completion_tokens_per_s"], 7.5)
        self.assertEqual(summary["latency_p50_s"], 1.0)
        self.assertEqual(S.throughput_summary([]), {"requests": 0})


class StabilityTests(unittest.TestCase):
    def test_diff_stability(self):
        runs = [{"grammar": 50.0, "math": 20.0}, {"grammar": 51.5, "math": 19.0}]
        stability = S.diff_stability(runs, ["grammar", "math"])
        self.assertEqual(stability["per_category"]["grammar"]["spread"], 1.5)
        self.assertEqual(stability["noise_floor"], 1.5)
        single = S.diff_stability([runs[0]], ["grammar"])
        self.assertIsNone(single["noise_floor"])


class TotalTests(unittest.TestCase):
    def test_total_scores(self):
        categories = [
            S.finalize_category("a", 60, 2, 25.0, {}),
            S.finalize_category("b", 40, 1, None, {}),
            S.finalize_category("c", 90, 1, 0.0, {}),
        ]
        total = S.total_scores(categories)
        self.assertAlmostEqual(total["raw"], (120 + 40 + 90) / 4, places=2)
        expected = (S.normalize_score(60, 25) * 2 + 0.9) / 3
        self.assertAlmostEqual(total["normalized"], round(expected, 4))
        self.assertIsNone(S.total_scores([])["normalized"])

    def test_finalize(self):
        category = S.finalize_category("x", 75, 5, 50.0, {"k": 1})
        self.assertEqual(category["normalized"], 0.5)
        self.assertEqual(category["score"], 75)
        self.assertEqual(category["n"], 0)


if __name__ == "__main__":
    unittest.main()
