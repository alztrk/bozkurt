"""Baglam kurucusu ve konum/mesafe etiketlerinin birim testleri (CPU)."""

import unittest

import v2path  # noqa: F401 - sys.path kurulumu
import bench_tasks as T
from run_bench import _context_position_label, _distance_bucket, build_context


class StubVocab:
    """Her karakteri ayri bir token yapan sahte sozluk (id < 256)."""

    def encode(self, text: str) -> list[int]:
        return [ord(char) % 200 + 1 for char in text]


class BuildContextTests(unittest.TestCase):
    def setUp(self):
        self.vocab = StubVocab()

    def test_single_needle(self):
        needle = T.CONTEXT_NEEDLE_TEMPLATE.format(code="4718", city="Kars")
        sequence, placements, prompt_tokens = build_context(
            self.vocab, 512, [(0.5, needle)], "Gizli kod nedir?", ["4718", "2361"], 2048)
        self.assertEqual(len(placements), 1)
        self.assertLessEqual(prompt_tokens, 512)
        self.assertEqual(placements[0]["needle"], needle)
        self.assertGreater(placements[0]["position"], 0)
        # Igne dizide tam bir kez bulunur.
        needle_ids = self.vocab.encode(needle)
        joined = ",".join(map(str, sequence))
        self.assertEqual(joined.count(",".join(map(str, needle_ids))), 1)

    def test_multi_needles_ordered_and_within_bounds(self):
        needles = [(fraction, T.CONTEXT_NEEDLE_TEMPLATE.format(
            code=needle["code"], city=needle["city"]))
            for fraction, needle in zip(T.CONTEXT_MULTI_POSITIONS, T.CONTEXT_NEEDLES)]
        sequence, placements, prompt_tokens = build_context(
            self.vocab, 1024, needles, "Gizli şehir: Kars. Bu şehrin gizli kodu nedir?",
            ["4718", "2361", "8094", "1527"], 2048)
        self.assertEqual(len(placements), 3)
        positions = [p["position"] for p in placements]
        self.assertEqual(positions, sorted(positions))
        for placement in placements:
            self.assertLess(placement["position"], len(sequence))
        self.assertLessEqual(prompt_tokens, 1024)
        # Uzunluklar sirasiyla bas/orta/son bolgelerine dusuyor.
        labels = [_context_position_label(p["fraction"]) for p in placements]
        self.assertEqual(labels, ["bas", "orta", "son"])

    def test_max_model_len_cap(self):
        needle = T.CONTEXT_NEEDLE_TEMPLATE.format(code="4718", city="Kars")
        _, _, prompt_tokens = build_context(
            self.vocab, 8192, [(0.5, needle)], "Gizli kod nedir?", ["4718", "2361"], 2048)
        self.assertLessEqual(prompt_tokens, 2048)

    def test_deterministic(self):
        needle = T.CONTEXT_NEEDLE_TEMPLATE.format(code="4718", city="Kars")
        first = build_context(self.vocab, 512, [(0.3, needle)], "Soru?", ["1", "2"], 2048)
        second = build_context(self.vocab, 512, [(0.3, needle)], "Soru?", ["1", "2"], 2048)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])

    def test_labels_and_buckets(self):
        self.assertEqual(_context_position_label(0.0), "bas")
        self.assertEqual(_context_position_label(0.5), "orta")
        self.assertEqual(_context_position_label(0.9), "son")
        self.assertEqual(_distance_bucket(10), "<256")
        self.assertEqual(_distance_bucket(300), "256-768")
        self.assertEqual(_distance_bucket(1000), ">=768")


if __name__ == "__main__":
    unittest.main()
