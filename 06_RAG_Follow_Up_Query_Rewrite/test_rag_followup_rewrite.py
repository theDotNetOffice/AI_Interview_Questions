"""Unit tests for Episode 6. Run: python test_rag_followup_rewrite.py"""
import unittest

import rag_followup_rewrite as rf


class FollowUpTests(unittest.TestCase):
    def setUp(self):
        docs = [{"page": p, "title": t, "text": x} for p, (t, x) in rf.PAGES.items()]
        self.index = rf.VectorIndex(docs)
        self.history = [("How many days of paternity leave do I get?",
                         "You get 15 working days of paid paternity leave.")]

    def test_last_message_alone_finds_the_wrong_page(self):
        self.assertEqual(self.index.search("Can I split it?")[0][0], "split-shift")

    def test_pronoun_is_replaced_with_the_topic(self):
        q = rf.rewrite(self.history, "Can I split it?")
        self.assertEqual(q, "Can I split the paternity leave?")
        self.assertEqual(self.index.search(q)[0][0], "paternity-leave")

    def test_what_about_is_filled_in(self):
        self.assertEqual(rf.rewrite(self.history, "And for adoption?"), "What about adoption leave?")

    def test_nth_option_comes_from_the_bots_answer(self):
        history = [("What flight options do I have?",
                    "You can book economy class, or business class if the flight is long.")]
        self.assertEqual(rf.rewrite(history, "Who approves the second option?"),
                         "Who approves business class?")

    def test_standalone_question_is_left_unchanged(self):
        q = "How many sick days do I have?"
        self.assertEqual(rf.rewrite(self.history, q), q)

    def test_glued_chat_loses_a_new_topic(self):
        conv = rf.CONVERSATIONS[1]
        history = [(u, b) for u, b, _, _ in conv[:5]]
        found = [p for p, _ in self.index.search(rf.whole_chat_glued(history, conv[5][0]))]
        self.assertNotIn("sick-leave", found)

    def test_rewrite_beats_both_simple_strategies(self):
        scores = {name: rf.recall(rf.evaluate(self.index, rf.CONVERSATIONS, fn), "follow-up")
                  for name, fn in rf.STRATEGIES}
        self.assertEqual(scores["Rewrite, then search"], 1.0)
        self.assertLess(scores["Last message only"], 0.5)
        self.assertLess(scores["Whole chat glued"], 1.0)

    def test_demo_runs_and_writes_report(self):
        report = rf.run_demo()
        self.assertTrue((rf.OUTPUT_DIR / "followup_report.txt").exists())
        self.assertIn("Rewrite, then search", "\n".join(report.lines))


if __name__ == "__main__":
    unittest.main()
