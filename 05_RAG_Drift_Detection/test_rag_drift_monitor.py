"""Unit tests for Episode 5. Run: python test_rag_drift_monitor.py"""
import unittest

import rag_drift_monitor as rd


def docs(pages):
    return [dict(p, id="%s_v%d_%d" % (p["page"], p["version"], i)) for i, p in enumerate(pages)]


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.march, self.june = docs(rd._MARCH), docs(rd._JUNE)
        self.model = rd.FrozenVocabEmbedder([d["title"] + " " + d["text"] for d in self.march])

    def test_march_is_healthy(self):
        h = rd.monitor(rd.VectorIndex(self.model, self.march).search, self.march, rd.GOLDEN)
        self.assertGreaterEqual(h.recall, 0.9)
        self.assertEqual(h.duplicate_titles, 0)
        self.assertEqual(h.near_empty_chunks, 0)

    def test_june_drift_is_detected(self):
        base = rd.monitor(rd.VectorIndex(self.model, self.march).search, self.march, rd.GOLDEN)
        now = rd.monitor(rd.VectorIndex(self.model, self.june).search, self.june, rd.GOLDEN)
        self.assertLess(now.recall, base.recall)
        self.assertTrue(any(w.startswith("ALERT") for w in rd.warnings(now, base)))

    def test_new_words_are_unknown_to_the_frozen_model(self):
        self.assertEqual(self.model.embed("FlashPass Urbanloom BFD"), {})

    def test_low_score_questions_are_the_new_topics(self):
        h = rd.monitor(rd.VectorIndex(self.model, self.june).search, self.june, rd.GOLDEN + rd.JUNE_QUESTIONS)
        self.assertEqual({q for q, _ in h.low_score_questions}, {q for q, _ in rd.JUNE_QUESTIONS})

    def test_retire_keeps_only_latest_version(self):
        kept = rd.retire_old_versions(self.june)
        self.assertEqual([d["version"] for d in kept if d["page"] == "returns"], [3])

    def test_drop_near_empty_removes_junk_only(self):
        kept = rd.drop_near_empty(self.june)
        self.assertFalse(any(d["page"].startswith("lookbook-pdf") for d in kept))
        self.assertEqual(len(self.june) - len(kept), 16)

    def test_fixes_bring_recall_back(self):
        cleaned = rd.drop_near_empty(rd.retire_old_versions(self.june))
        fixed = rd.hybrid_search(rd.VectorIndex(self.model, cleaned), rd.KeywordIndex(cleaned))
        self.assertGreaterEqual(rd.recall_at_k(fixed, cleaned, rd.GOLDEN), 0.9)
        self.assertEqual(rd.recall_at_k(fixed, cleaned, rd.JUNE_QUESTIONS), 1.0)

    def test_demo_runs_and_writes_report(self):
        report = rd.run_demo()
        self.assertTrue((rd.OUTPUT_DIR / "drift_report.txt").exists())
        self.assertIn("ALERT", "\n".join(report.lines))


if __name__ == "__main__":
    unittest.main()
