"""Unit tests for Episode 3. Run: python test_rag_cache_invalidation.py"""
import unittest

import rag_cache_invalidation as rc


class CacheInvalidationTests(unittest.TestCase):
    def setUp(self):
        self.store = rc.DocStore(rc._PAGES)
        self.cache = rc.SemanticCache(self.store)
        for q in rc.QUESTIONS_0900:
            rc.ask_fixed(self.cache, q, rc.secs("09:00:00"))

    def change_fd_rate(self):
        c = rc._CHANGES[0]
        self.store.update(c["doc_id"], c["version"], c["text"])

    def test_answers_store_sources_with_versions(self):
        sources = [e.sources for e in self.cache.entries.values()]
        self.assertIn({"fd-rates": 4}, sources)

    def test_paraphrase_hits_the_same_entry(self):
        self.assertIsNotNone(self.cache.get(rc.PARAPHRASE_1010))

    def test_invalidate_removes_only_dependent_entries(self):
        self.change_fd_rate()
        self.assertEqual(self.cache.invalidate_document("fd-rates"), 1)
        self.assertEqual(len(self.cache.entries), 2)
        self.assertNotIn("fd-rates", self.cache.deps)

    def test_validate_on_read_catches_a_lost_event(self):
        self.change_fd_rate()                               # no invalidate call: the event was lost
        self.assertIsNone(self.cache.get(rc.PARAPHRASE_1010))
        answer, _ = rc.ask_fixed(self.cache, rc.PARAPHRASE_1010, rc.secs("10:10:00"))
        self.assertIn("6.90%", answer)

    def test_safe_put_refuses_an_old_version(self):
        answer, sources = rc.llm_answer(self.store, "one-year FD rate")
        self.change_fd_rate()
        self.assertFalse(self.cache.safe_put("one-year FD rate", answer, sources, rc.secs("10:00:03")))

    def test_scoped_entries_never_reach_another_audience(self):
        self.cache.put("What is my balance?", "Rs 52,300", {"savings-charges": 2}, 0, scope="user:101")
        self.assertIsNone(self.cache.get("What is my balance?", scope="user:202"))
        self.assertIsNotNone(self.cache.get("What is my balance?", scope="user:101"))

    def test_naive_cache_serves_the_old_rate(self):
        naive = rc.NaiveCache()
        rc.ask_naive(naive, self.store, rc.QUESTIONS_0900[0], rc.secs("09:00:00"))
        self.change_fd_rate()
        answer, how = rc.ask_naive(naive, self.store, rc.PARAPHRASE_1010, rc.secs("10:10:00"))
        self.assertEqual((how, "7.10%" in answer), ("cache hit", True))


if __name__ == "__main__":
    unittest.main()
