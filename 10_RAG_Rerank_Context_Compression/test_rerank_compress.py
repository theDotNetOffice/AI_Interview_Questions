"""Unit tests for Episode 10. Run: python test_rerank_compress.py"""
import unittest

import rerank_compress as rc


class RerankTests(unittest.TestCase):
    def setUp(self):
        rc.make_sample_data()
        self.chunks = rc.load_manual(rc.DATA_DIR / "manual.json")
        self.search = rc.VectorSearch(self.chunks)
        self.q = "What is the reset procedure for the X200 router?"

    def chunk(self, cid):
        return next(c for c in self.chunks if c["id"] == cid)

    def test_first_search_ranks_the_right_chunk_twelfth(self):
        self.assertEqual(rc.rank_of(self.search.search(self.q, rc.WIDE_K), "x200_reset"), 12)

    def test_reranking_moves_it_to_first(self):
        ranked = rc.rerank(self.q, self.search.search(self.q, rc.WIDE_K))
        self.assertEqual(ranked[0]["id"], "x200_reset")

    def test_reranker_notices_the_wrong_model(self):
        self.assertGreater(rc.rerank_score(self.q, self.chunk("x200_reset")),
                           rc.rerank_score(self.q, self.chunk("x100_reset")))

    def test_near_duplicate_warnings_are_kept_once(self):
        warnings = [c for c in self.chunks if c["topic"] == "warning"]
        self.assertEqual(len(warnings), 5)
        self.assertEqual(len(rc.remove_near_duplicates(warnings)), 1)

    def test_threshold_can_send_fewer_than_five(self):
        sent = rc.rerank_and_compress(self.search, "How do I update the firmware on the X300?")
        self.assertEqual([c["id"] for c in sent], ["x300_firmware"])

    def test_compression_keeps_numbers_model_names_and_the_page(self):
        c = rc.compress("What does a blinking amber light mean on the X100?", self.chunk("x100_lights"))
        self.assertIn("X100", c["text"])
        self.assertIn("Blinking amber: no internet connection", c["text"])
        self.assertEqual(c["source"], "page 10")
        self.assertLess(rc.count_tokens(c["text"]), rc.count_tokens(self.chunk("x100_lights")["text"]))

    def test_rerank_and_compress_beats_raising_top_k(self):
        qs = rc.QUESTIONS
        top20 = rc.summary(rc.evaluate(self.search, qs, lambda s, q: rc.top_k(s, q, 20)))
        best = rc.summary(rc.evaluate(self.search, qs, rc.rerank_and_compress))
        self.assertEqual(best["recall"], 1.0)
        self.assertEqual(best["accuracy"], 1.0)
        self.assertLess(best["tokens"] * 5, top20["tokens"])

    def test_demo_runs_and_writes_report(self):
        rc.run_demo()
        self.assertTrue((rc.OUTPUT_DIR / "rerank_report.txt").exists())
        self.assertTrue((rc.OUTPUT_DIR / "rerank_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
