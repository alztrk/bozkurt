"""Gorev setlerinin yapisal dogrulamasi (CPU, saf Python)."""

import re
import unittest

import v2path  # noqa: F401 - sys.path kurulumu
import bench_tasks as T


class McTaskTests(unittest.TestCase):
    def check_mc(self, items, name, choices=4):
        self.assertTrue(items, name)
        ids = [item["id"] for item in items]
        self.assertEqual(len(ids), len(set(ids)), f"{name}: yinelenen id")
        for item in items:
            self.assertIn(item["answer"], range(len(item["choices"])), item["id"])
            self.assertEqual(len(item["choices"]), choices, item["id"])
            self.assertEqual(len(set(item["choices"])), choices,
                             f"{item['id']}: yinelenen secenek")
        # Konum dengesi: her indeks round-robin dagitilir.
        positions = [item["answer"] for item in items]
        counts = [positions.count(i) for i in range(choices)]
        self.assertLessEqual(max(counts) - min(counts), 1,
                             f"{name}: cevap konumlari dengeli degil: {counts}")

    def test_knowledge(self):
        self.check_mc(T.KNOWLEDGE, "knowledge")
        self.assertGreaterEqual(len(T.KNOWLEDGE), 48)
        langs = [item["lang"] for item in T.KNOWLEDGE]
        self.assertEqual(langs.count("tr"), langs.count("en"),
                         "knowledge: TR/EN dengesi bozuk")

    def test_math(self):
        self.check_mc(T.MATH, "math")
        self.assertGreaterEqual(len(T.MATH), 40)

    def test_logic(self):
        self.check_mc(T.LOGIC, "logic")
        self.assertGreaterEqual(len(T.LOGIC), 32)

    def test_code(self):
        self.check_mc(T.CODE, "code")
        self.assertGreaterEqual(len(T.CODE), 20)
        for item in T.CODE:
            self.assertIn(item["expected"], item["choices"])
            self.assertEqual(item["choices"][item["answer"]], item["expected"])

    def test_balance_helper_exact(self):
        items = [{"id": str(i), "choices": ["a", "b", "c", "d"], "answer": 0}
                 for i in range(8)]
        balanced = T.balance_answer_positions(items)
        self.assertEqual([item["answer"] for item in balanced], [0, 1, 2, 3] * 2)
        for original, item in zip(items, balanced):
            self.assertEqual(item["choices"][item["answer"]], "a")
            self.assertEqual(sorted(item["choices"]), sorted(original["choices"]))

    def test_rotate_choices(self):
        choices, answer = T.rotate_choices(["x", "y", "z"], 0, 2)
        self.assertEqual(answer, 2)
        self.assertEqual(choices[2], "x")
        self.assertEqual(sorted(choices), ["x", "y", "z"])


class LanguageModelingTaskTests(unittest.TestCase):
    def test_texts(self):
        self.assertGreaterEqual(len(T.BPB_TEXTS), 16)
        ids = [doc["id"] for doc in T.BPB_TEXTS]
        self.assertEqual(len(ids), len(set(ids)))
        for lang in ("tr", "en"):
            docs = [doc for doc in T.BPB_TEXTS if doc["lang"] == lang]
            self.assertGreaterEqual(len(docs), 8, f"{lang}: yeterli belge yok")
        for doc in T.BPB_TEXTS:
            self.assertIn(doc["lang"], ("tr", "en"))
            self.assertTrue(doc["cat"])
            self.assertGreater(len(doc["text"]), 150, doc["id"])
        cats = {doc["cat"] for doc in T.BPB_TEXTS}
        self.assertGreaterEqual(len(cats), 5, "kategori cesitliligi az")


class GrammarTaskTests(unittest.TestCase):
    def test_pairs(self):
        pairs = T.GRAMMAR_PAIRS
        self.assertGreaterEqual(len(pairs), 80)
        ids = [pair["id"] for pair in pairs]
        self.assertEqual(len(ids), len(set(ids)))
        seen = set()
        for pair in pairs:
            self.assertNotEqual(pair["good"], pair["bad"], pair["id"])
            self.assertIn(pair["lang"], ("tr", "en"))
            self.assertTrue(pair["cat"])
            key = (pair["good"], pair["bad"])
            self.assertNotIn(key, seen, "yinelenen cift")
            seen.add(key)
        by_lang = [pair["lang"] for pair in pairs]
        self.assertEqual(by_lang.count("tr"), by_lang.count("en"),
                         "grammar: TR/EN dengesi bozuk")


class GenerationTaskTests(unittest.TestCase):
    def test_prompts(self):
        prompts = T.GENERATION_PROMPTS
        self.assertGreaterEqual(len(prompts), 20)
        self.assertEqual(len({p["prompt"] for p in prompts}), len(prompts))
        self.assertEqual(sum(p["lang"] == "tr" for p in prompts),
                         sum(p["lang"] == "en" for p in prompts))


class InstructionTaskTests(unittest.TestCase):
    def test_items(self):
        items = T.INSTRUCTION
        self.assertGreaterEqual(len(items), 16)
        self.assertEqual(len({item["id"] for item in items}), len(items))
        for item in items:
            re.compile(item["check"])  # gecerli regex
            self.assertTrue(item["prompt"])
        self.assertEqual(sum(i["lang"] == "tr" for i in items),
                         sum(i["lang"] == "en" for i in items))


class ContextTaskTests(unittest.TestCase):
    def test_constants(self):
        codes = [needle["code"] for needle in T.CONTEXT_NEEDLES]
        cities = [needle["city"] for needle in T.CONTEXT_NEEDLES]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(len(cities), len(set(cities)))
        self.assertEqual(T.CONTEXT_LENGTHS, [512, 1024, 2048])
        self.assertEqual(T.CONTEXT_MULTI_COUNT, 3)
        for _, fraction in T.CONTEXT_SINGLE_POSITIONS:
            self.assertTrue(0 <= fraction <= 1)
        self.assertEqual(len(T.CONTEXT_FILLER_PARAGRAPHS), 6)
        for paragraph in T.CONTEXT_FILLER_PARAGRAPHS:
            self.assertGreater(len(paragraph), 100)


if __name__ == "__main__":
    unittest.main()
