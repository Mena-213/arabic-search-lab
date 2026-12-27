import unittest

from search import Index, evaluate, tokens


class SearchTests(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(tokens("إِجَابـة ١٢، عَلَى"), ["اجابة", "12", "علي"])
        self.assertNotEqual(tokens("إجابة", False), tokens("اجابة", False))

    def test_ranking(self):
        index = Index([{"id": "b", "text": "كتاب جديد"}, {"id": "a", "text": "كتاب كتاب"}])
        self.assertEqual(index.rank("كتاب")[0][0], "a")
        self.assertEqual(index.rank("مجهول"), [])
        cases = [{"query": "كتاب", "relevant": "b"}, {"query": "؟", "relevant": "a"}]
        self.assertEqual(evaluate(index, cases)["mrr@5"], 0.25)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            Index([{"id": "a", "text": "كتاب"}] * 2)
