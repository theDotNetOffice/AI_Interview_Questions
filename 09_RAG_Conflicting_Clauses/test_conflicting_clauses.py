"""Unit tests for Episode 9. Run: python test_conflicting_clauses.py"""
import unittest

import conflicting_clauses as cc


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.chunks = []
        for d in cc.DOCUMENTS:
            for i, (topic, text) in enumerate(d["clauses"]):
                meta = {k: v for k, v in d.items() if k != "clauses"}
                self.chunks.append({"name": f"{d['doc']}#{i + 1}", "topic": topic, "text": text, **meta})
        self.search = cc.BM25(self.chunks)

    def chunk(self, doc, topic):
        return next(c for c in self.chunks if c["doc"] == doc and c["topic"] == topic)

    def test_values_are_pulled_out_of_clauses(self):
        self.assertEqual(cc.value_of("the notice period is now 60 days' written notice"), "60 days")
        self.assertEqual(cc.value_of("the penalty is 5% of the order value"), "5%")

    def test_drafts_and_superseded_documents_are_filtered_out(self):
        self.assertFalse(cc.in_force(self.chunk("draft_amendment_2", "payment terms"), "invoices paid?"))
        self.assertFalse(cc.in_force(self.chunk("msa_2021", "liability cap"), "liability cap?"))

    def test_a_schedule_applies_only_inside_its_scope(self):
        sched = self.chunk("schedule_b_cold_chain", "late delivery penalty")
        self.assertFalse(cc.in_force(sched, "What is the late delivery penalty?"))
        self.assertTrue(cc.in_force(sched, "Late delivery penalty for cold chain?"))

    def test_same_topic_with_different_values_is_a_conflict(self):
        pair = [self.chunk("msa_2023", "notice period"), self.chunk("amendment_1_2025", "notice period")]
        self.assertEqual(len(cc.detect_conflict(pair, "notice period")), 2)

    def test_amendment_beats_the_master_agreement(self):
        pair = [self.chunk("msa_2023", "notice period"), self.chunk("amendment_1_2025", "notice period")]
        winner, rule = cc.resolve(pair)
        self.assertEqual((winner["doc"], rule), ("amendment_1_2025", "amendment over master"))

    def test_no_rule_means_show_both_and_flag(self):
        r = cc.handle(self.search, "When must customer data be deleted after the contract ends?", [])
        self.assertEqual(r["answer"], cc.CONFLICT)
        self.assertIn("check with legal", r["note"])

    def test_handler_answers_every_question_correctly(self):
        for q, want, _ in cc.QUESTIONS:
            self.assertEqual(cc.handle(self.search, q, [])["answer"], want, q)

    def test_naive_rag_gives_a_silent_wrong_answer(self):
        r = cc.naive_answer(self.search, cc.QUESTIONS[0][0])
        self.assertEqual(r["answer"], "30 days")
        self.assertFalse(r["warning"])


if __name__ == "__main__":
    unittest.main()
