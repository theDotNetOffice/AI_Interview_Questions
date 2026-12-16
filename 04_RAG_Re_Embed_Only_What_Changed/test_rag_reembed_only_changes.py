"""Unit tests for Episode 4. Run: python test_rag_reembed_only_changes.py"""
import unittest

import rag_reembed_only_changes as rr


class ReEmbedTests(unittest.TestCase):
    def setUp(self):
        self.model = rr.DemoEmbeddingModel()
        self.p = rr.SmartPipeline(self.model)
        self.p.sync_all(rr._DAY1)

    def test_unchanged_pages_cost_nothing(self):
        calls = self.model.calls
        self.p.sync_all(rr._DAY1)
        self.assertEqual(self.model.calls, calls)
        self.assertEqual(self.p.stats["pages_skipped"], len(rr._DAY1))

    def test_day2_embeds_only_changed_chunks(self):
        calls = self.model.calls
        self.p.sync_all(rr._DAY2)
        self.assertEqual(self.model.calls - calls, 3)

    def test_removed_page_vectors_are_deleted(self):
        self.p.sync_all(rr._DAY2)
        self.assertFalse(any(c.startswith("gift-cards") for c in self.p.index))

    def test_edited_chunk_gets_new_vector(self):
        old = self.p.index["returns#refund-time"]["key"]
        self.p.sync_all(rr._DAY2)
        self.assertNotEqual(self.p.index["returns#refund-time"]["key"], old)
        self.assertIn("3 to 5 working days", self.p.index["returns#refund-time"]["text"])

    def test_same_text_is_embedded_once(self):
        m = rr.DemoEmbeddingModel()
        p = rr.SmartPipeline(m)
        same = "# A\n## Note\nPrices include tax."
        p.sync_all({"a": same, "b": same.replace("# A", "# A")})
        self.assertEqual(m.calls, 1)

    def test_whitespace_is_not_a_change(self):
        self.assertEqual(rr.cache_key(self.model, "Prices  include\ntax."), rr.cache_key(self.model, "Prices include tax."))

    def test_model_version_is_part_of_the_key(self):
        v2 = rr.DemoEmbeddingModel(version="2")
        self.assertNotEqual(rr.cache_key(self.model, "hello"), rr.cache_key(v2, "hello"))

    def test_heading_chunks_survive_an_insert(self):
        text = rr._DAY1["shipping"]
        shifted = text.replace("Standard delivery", rr._SHIFT_SENTENCE + "Standard delivery")
        a, b = dict(rr.chunk_by_headings("s", text)), dict(rr.chunk_by_headings("s", shifted))
        self.assertEqual(sum(a[k] != b[k] for k in a), 1)
        fa, fb = dict(rr.chunk_fixed_size("s", text)), dict(rr.chunk_fixed_size("s", shifted))
        self.assertGreater(sum(fa.get(k) != v for k, v in fb.items()), 1)


if __name__ == "__main__":
    unittest.main()
