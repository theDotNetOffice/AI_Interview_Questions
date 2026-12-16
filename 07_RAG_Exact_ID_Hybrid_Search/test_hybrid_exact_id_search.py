"""Unit tests for Episode 7. Run: python test_hybrid_exact_id_search.py"""
import unittest

import hybrid_exact_id_search as h


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        docs = [{"name": n, "text": t, "ids": h.find_ids(t)} for n, t in h.NOTES.items()]
        self.s = h.Searcher(docs)

    def test_vector_search_returns_the_neighbouring_order(self):
        self.assertEqual(self.s.vector_only("Has order #1766 been delivered?"), "order-1767")

    def test_tokenizer_keeps_ids_whole(self):
        self.assertEqual(h.keyword_tokens("Order #1766 failed with ERR-4012"),
                         ["order", "1766", "failed", "err-4012"])

    def test_ids_are_found_in_the_question(self):
        self.assertEqual(h.find_ids("Is order #1776 late? I also saw ERR-4021."), ["1776", "err-4021"])

    def test_rrf_adds_one_over_sixty_plus_rank(self):
        merged = dict(h.rrf([("a", 9.0), ("b", 1.0)], [("b", 5.0)]))
        self.assertAlmostEqual(merged["a"], 1 / 61)
        self.assertAlmostEqual(merged["b"], 1 / 62 + 1 / 61)

    def test_id_filter_gets_the_exact_order(self):
        for q, want, _ in h.QUESTIONS:
            self.assertEqual(self.s.hybrid_with_id_filter(q), want, q)

    def test_missing_id_is_not_found_and_close_ids_are_offered(self):
        self.assertEqual(self.s.hybrid_with_id_filter("Where is order #1677?"), h.NOT_FOUND)
        self.assertIn("#1667 or #1676", self.s.not_found_message("Where is order #1677?"))

    def test_keyword_search_misses_questions_in_other_words(self):
        self.assertEqual(self.s.keyword_only("Can I get my money back for a broken item?"), h.NOT_FOUND)
        self.assertEqual(self.s.vector_only("Can I get my money back for a broken item?"), "refund-damaged")

    def test_demo_runs_and_writes_report(self):
        report = h.run_demo()
        self.assertTrue((h.OUTPUT_DIR / "hybrid_report.txt").exists())
        self.assertIn("Hybrid + ID filter", "\n".join(report.lines))


if __name__ == "__main__":
    unittest.main()
