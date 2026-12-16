"""Unit tests for Episode 8. Run: python test_financial_pdf_search.py"""
import unittest

import financial_pdf_search as f


class FinancialSearchTests(unittest.TestCase):
    def setUp(self):
        self.p = f.Pipelines({n: f.report_text(n) for n in f.REPORTS})

    def test_table_rows_carry_their_own_labels(self):
        row = self.p.by_name["demo_capital_q2_fy25:broking:net-profit:q2-fy25"]
        self.assertEqual((row["value"], row["unit"], row["page"]), (412.0, "crore", 18))
        self.assertIn("Broking segment, Net profit, Q2 FY25: 412 crore (page 18)", row["text"])

    def test_brackets_mean_a_loss(self):
        self.assertEqual(f.to_number("(18)"), -18.0)
        self.assertEqual(f.to_number("1,284"), 1284.0)

    def test_period_is_read_from_the_question(self):
        self.assertEqual(f.read_period("Broking revenue in Q2 FY25?"), ("Q2", "FY25"))
        self.assertIsNone(f.read_period("What was broking revenue last year?"))

    def test_short_forms_are_expanded(self):
        self.assertIn("net profit", f.expand_short_forms("What was the PAT of lending?"))

    def test_naive_chunks_read_last_years_column(self):
        got, _ = self.p.naive("What was the net profit of the broking segment in Q2 FY25?")
        self.assertTrue(got.startswith("385"))

    def test_full_pipeline_gets_every_number_exactly(self):
        for q, want in f.QUESTIONS:
            got, _ = self.p.full_pipeline(q)
            self.assertEqual(got, want, q)

    def test_verify_blocks_a_number_not_in_the_cited_row(self):
        row = self.p.by_name["demo_capital_q2_fy25:broking:net-profit:q2-fy25"]
        self.assertTrue(f.verify("It was 412 crore (page 18).", row))
        self.assertFalse(f.verify("It was 385 crore (page 18).", row))

    def test_demo_runs_and_writes_report(self):
        report = f.run_demo()
        self.assertTrue((f.OUTPUT_DIR / "financial_report.txt").exists())
        self.assertIn("Full pipeline", "\n".join(report.lines))


if __name__ == "__main__":
    unittest.main()
