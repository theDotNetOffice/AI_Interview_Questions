"""Unit tests for Episode 2. Run: python test_rag_fresh_retrieval.py"""
import unittest

import rag_fresh_retrieval as rf


class FreshRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = rf.Index()
        rf.upsert_document(self.index, "earbuds", "# Earbuds\nPrice of the earbuds: Rs 1,999.")
        for row in rf._CATALOG[1:]:                      # a few other pages, like a real index
            rf.upsert_document(self.index, row["doc_id"], row["text"])

    def test_upsert_replaces_old_chunks(self):
        v = rf.upsert_document(self.index, "earbuds", "# Earbuds\nPrice of the earbuds: Rs 1,499.")
        self.assertEqual(v, 2)
        self.assertNotIn(("earbuds", 1), self.index.chunks)
        self.assertIn("1,499", self.index.search("price of the earbuds")[2])

    def test_queries_see_old_version_until_pointer_flips(self):
        self.index.chunks[("earbuds", 2)] = rf.to_chunks("# Earbuds\nPrice of the earbuds: Rs 1,499.")
        self.assertIn("1,999", self.index.search("price of the earbuds")[2])   # step 1 done, step 2 not yet

    def test_delete_removes_every_chunk(self):
        self.assertEqual(rf.delete_document(self.index, "earbuds"), 1)
        self.assertFalse([k for k in self.index.chunks if k[0] == "earbuds"])
        self.assertNotIn("earbuds", self.index.current)

    def test_hash_skips_unchanged_content(self):
        ix = rf.FreshIndexer(rf.Index())
        ix.load([{"doc_id": "a", "updated_at": "09:00:00", "text": "# A\nAlpha text here."}])
        ix.run([{"at": "10:00:00", "op": "upsert", "doc_id": "a", "text": "# A\nAlpha text here."}], rf.secs("10:02:00"))
        self.assertEqual((ix.skipped, ix.reindexed), (["a"], []))

    def test_watermark_processes_each_change_once(self):
        ix = rf.FreshIndexer(rf.Index())
        ix.load([{"doc_id": "a", "updated_at": "09:00:00", "text": "# A\nAlpha."}])
        changes = [{"at": "10:00:00", "op": "upsert", "doc_id": "a", "text": "# A\nBeta."}]
        ix.run(changes, rf.secs("10:02:00"))
        ix.run(changes, rf.secs("10:04:00"))
        self.assertEqual(ix.reindexed, ["a"])

    def test_cache_misses_after_document_changes(self):
        cache = rf.VersionedCache(self.index)
        cache.put("q", "earbuds", 1, "Rs 1,999")
        self.assertEqual(cache.get("q"), "Rs 1,999")
        rf.upsert_document(self.index, "earbuds", "# Earbuds\nPrice of the earbuds: Rs 1,499.")
        self.assertIsNone(cache.get("q"))

    def test_full_run_is_fresh_and_within_target(self):
        report = rf.main()
        self.assertIn("Fresh: Wireless earbuds: Sale price of the wireless earbuds: Rs 1,499.", report)
        self.assertIn("Fresh: FESTIVE10 has ended.", report)
        self.assertIn("inside the 5 minute target", report)
        self.assertIn("Re-indexed 3 of 6 documents", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
