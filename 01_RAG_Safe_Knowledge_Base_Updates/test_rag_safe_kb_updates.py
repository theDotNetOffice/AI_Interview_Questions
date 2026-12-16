"""Tests for Episode 1. Open in VS Code or PyCharm and press Run,
or from a terminal:  python test_rag_safe_kb_updates.py"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works from any IDE or folder

import rag_safe_kb_updates as kb   # noqa: E402


class KnowledgeBaseReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name)
        kb.create_sample_data(cls.data)
        cls.golden = kb.SAMPLE_GOLDEN_SET
        cls.v41, cls.v41_docs = kb.build_index("v41", cls.data / "kb_v41")
        cls.v42, cls.v42_docs = kb.build_index("v42", cls.data / "kb_v42")
        cls.v43, cls.v43_docs = kb.build_index("v43", cls.data / "kb_v43")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_live_version_scores_full_marks(self):
        self.assertEqual(kb.evaluate(self.v41, self.golden).score, 1.0)

    def test_bad_update_is_caught_by_data_checks(self):
        problems = kb.data_checks(self.v42_docs, self.v41_docs)
        self.assertTrue(any(p.startswith("EMPTY") and "refund_policy" in p for p in problems))
        self.assertTrue(any(p.startswith("DUPLICATE") and "shipping_old_copy" in p for p in problems))

    def test_bad_update_scores_lower_and_is_blocked(self):
        cand, live = kb.evaluate(self.v42, self.golden), kb.evaluate(self.v41, self.golden)
        self.assertLess(cand.score, live.score)
        self.assertFalse(kb.release_gate(cand, live, data_problems=[]).approved)

    def test_fixed_update_passes_the_gate(self):
        problems = kb.data_checks(self.v43_docs, self.v41_docs)
        cand, live = kb.evaluate(self.v43, self.golden), kb.evaluate(self.v41, self.golden)
        self.assertEqual(problems, [])
        self.assertTrue(kb.release_gate(cand, live, problems).approved)

    def test_canary_is_sticky_and_close_to_five_percent(self):
        self.assertEqual(kb.canary_bucket("user-42", 5), kb.canary_bucket("user-42", 5))
        share = sum(kb.canary_bucket(f"user-{i}", 5) for i in range(10_000)) / 10_000
        self.assertAlmostEqual(share, 0.05, delta=0.01)

    def test_alias_swap_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = kb.AliasStore(Path(tmp) / "aliases.json")
            store.swap("kb-live", "v41")
            self.assertEqual(store.swap("kb-live", "v43"), "v41")
            self.assertEqual(store.rollback("kb-live"), "v41")
            self.assertEqual(store.get("kb-live"), "v41")

    def test_index_versions_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.v41.save(Path(tmp))
            with self.assertRaises(FileExistsError):
                self.v41.save(Path(tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
