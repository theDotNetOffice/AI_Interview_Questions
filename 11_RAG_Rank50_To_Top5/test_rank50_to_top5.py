"""Unit tests for Episode 11. Run: python test_rank50_to_top5.py"""
import unittest

import rank50_to_top5 as rt


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        rt.make_sample_data()
        self.chunks = rt.load_chunks(rt.DATA_DIR / "helpdesk_kb.json")
        self.glossary = rt.load_glossary(rt.DATA_DIR / "glossary.json")
        self.r = rt.Retriever(self.chunks, self.glossary)
        self.q = "How do I get access to the shared finance drive?"

    def test_plain_vector_ranks_the_right_chunk_fiftieth(self):
        self.assertEqual(rt.rank_of(self.r.step1_plain(self.q), "netstore-2"), 50)

    def test_plain_vector_puts_the_laptop_hard_drive_first(self):
        self.assertEqual(self.r.step1_plain(self.q)[0]["id"], "harddrive-2")

    def test_title_and_section_help_but_not_enough(self):
        c = next(c for c in self.chunks if c["id"] == "netstore-2")
        self.assertTrue(rt.contextual_text(c).startswith("Requesting access to network storage > Shared drives"))
        rank = rt.rank_of(self.r.step2_context(self.q), "netstore-2")
        self.assertLess(rank, 50)
        self.assertGreater(rank, 5)

    def test_glossary_adds_the_company_words(self):
        expanded = rt.expand_query(self.q, self.glossary)
        self.assertIn("network storage", expanded)
        self.assertIn("FIN READ", expanded)

    def test_keyword_search_matches_the_group_name_exactly(self):
        self.assertIn("fin_read", rt.words("Pick FIN READ for read-only"))
        kw = rt.KeywordSearch([c for c in self.chunks if not c["archived"]], rt.contextual_text)
        self.assertEqual(kw.search("FIN READ")[0]["id"], "netstore-2")

    def test_rrf_lifts_a_chunk_that_is_high_in_either_list(self):
        a, b, c = ({"id": x, "section": "s"} for x in "abc")
        fused = rt.rrf([a, b, c], [c, a, b])
        self.assertEqual([x["id"] for x in fused], ["a", "c", "b"])

    def test_hybrid_puts_every_right_chunk_in_the_top_five_and_skips_archived(self):
        ranks = []
        for q, right in rt.QUESTIONS:
            results = self.r.step3_hybrid(q)
            self.assertFalse(any(c["archived"] for c in results))
            ranks.append(rt.rank_of(results, right))
        m = rt.metrics(ranks)
        self.assertEqual(m["recall_at_5"], 1.0)
        plain = rt.metrics([rt.rank_of(self.r.step1_plain(q), right) for q, right in rt.QUESTIONS])
        self.assertGreater(m["mrr"], plain["mrr"] * 2)

    def test_demo_runs_and_writes_report(self):
        rt.run_demo()
        self.assertTrue((rt.OUTPUT_DIR / "retrieval_report.txt").exists())
        self.assertTrue((rt.OUTPUT_DIR / "retrieval_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
