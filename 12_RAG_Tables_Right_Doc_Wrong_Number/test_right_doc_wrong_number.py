"""Unit tests for Episode 12. Run: python -m unittest test_right_doc_wrong_number.py"""
import tempfile
import unittest
from datetime import date
from pathlib import Path

import right_doc_wrong_number as m


class TableQATests(unittest.TestCase):
    def setUp(self):
        self.cells, self.flagged, self.headers = m.parse_table(m.PAGE_TEXT)

    def test_periods_follow_the_indian_financial_year(self):
        self.assertEqual(m.normalise_period("Quarter ended 30.09.2024"), "Q2 FY25")
        self.assertEqual(m.normalise_period("Quarter ended 30.06.2024"), "Q1 FY25")
        self.assertEqual(m.normalise_period("Quarter ended 30.09.2023"), "Q2 FY24")
        self.assertEqual(m.normalise_period("Half year ended 30.09.2024"), "H1 FY25")
        self.assertEqual(m.normalise_period("Quarter ended 31.03.2025"), "Q4 FY25")

    def test_parser_rebuilds_five_columns_and_flags_the_short_row(self):
        self.assertEqual(len(self.headers), 5)
        self.assertEqual(self.flagged, ["Exceptional items"])
        self.assertFalse(any(c.metric == "Exceptional items" for c in self.cells))
        self.assertEqual(m.check_totals(self.cells, self.flagged), [])

    def test_question_becomes_a_lookup(self):
        self.assertEqual(m.parse_question("What was the NII in Q2 FY25?"), ("Net interest income", "Q2 FY25"))
        self.assertEqual(m.parse_question("How much was opex in H1 FY24?"), ("Operating expenses", "H1 FY24"))

    def test_last_quarter_is_worked_out_from_today(self):
        self.assertEqual(m.last_completed_quarter(date(2024, 11, 15)), "Q2 FY25")
        self.assertEqual(m.last_completed_quarter(date(2024, 5, 2)), "Q4 FY24")

    def test_naive_reader_slips_to_the_neighbouring_column(self):
        flat = m.flatten(m.PAGE_TEXT)
        self.assertEqual(m.naive_answer(flat, "What was the net interest income in Q2 FY25?"), "29,837")
        self.assertEqual(m.naive_answer(flat, "What were exceptional items in H1 FY25?"), "-")

    def test_lookup_returns_the_exact_cell_with_its_source(self):
        value, header, answer = m.smart_answer(self.cells, self.flagged, "What was the net interest income in Q2 FY25?")
        self.assertEqual(value, "30,114")
        self.assertEqual(header, "Quarter ended 30.09.2024")
        self.assertIn("page 4", answer)
        self.assertEqual(m.smart_answer(self.cells, self.flagged, "What were exceptional items in H1 FY25?")[0], "NEEDS REVIEW")

    def test_verify_blocks_a_number_that_does_not_match_the_cell(self):
        cell = m.lookup(self.cells, "Net interest income", "Q2 FY25")
        self.assertTrue(m.verify(m.write_answer(cell), cell))
        self.assertFalse(m.verify("Net interest income in Q2 FY25 was ₹29,837 crore.", cell))
        self.assertEqual(m.route("Why did other income rise?"), "text")

    def test_demo_scores_and_writes_both_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = (m.DATA_DIR, m.OUT_DIR)
            m.DATA_DIR, m.OUT_DIR = Path(tmp) / "sample_data", Path(tmp) / "output"
            try:
                scores = m.run_demo()
                self.assertEqual(scores["smart"], 1.0)
                self.assertLess(scores["naive"], 0.5)
                self.assertTrue((m.OUT_DIR / "table_qa_report.txt").exists())
                self.assertTrue((m.OUT_DIR / "table_qa_results.json").exists())
            finally:
                m.DATA_DIR, m.OUT_DIR = old


if __name__ == "__main__":
    unittest.main()
