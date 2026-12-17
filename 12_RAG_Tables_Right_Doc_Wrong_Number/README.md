# Episode 12: Why RAG Finds the Right Document but Gives the Wrong Number | Reliable Answers From Tables

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `right_doc_wrong_number.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.8 or newer, standard library only.

From a terminal it's the same:
```bash
python right_doc_wrong_number.py
python test_right_doc_wrong_number.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/demo_bank_results_page4.txt` | The quarterly results page of a made-up bank, as a PDF-to-text tool returns it: three quarter columns, two half-year columns, and one row where a dash went missing. Created on the first run if missing |
| `sample_data/questions.json` | 9 number questions with the exact expected answer, including the neighbouring quarter, the same quarter last year and "last quarter" |
| `output/table_qa_report.txt` | Every question with the expected answer, the naive answer and the lookup answer, plus exact match accuracy |
| `output/table_qa_results.json` | The same, with the column header and the answer sentence for each question |

## What it demonstrates
"What was the net interest income in Q2 FY25?" Retrieval finds the right page and the right row, but a reader that takes numbers by position from flattened text answers **29,837** (the Q1 FY25 column). The right answer is **30,114**.

| Method | Exact match |
|---|---|
| 1 Naive positional reader (flattened text) | 22% |
| 2 Grid + periods + lookup | **100%** |

1. **Extract a grid, then check it:** count the cells in every row and check that the parts add up to the totals. The row with a missing dash is flagged for review instead of answered.
2. **Store every cell:** metric, period, value, unit and page, because one row holds several periods.
3. **Normalise periods once:** "Quarter ended 30.09.2024" becomes Q2 FY25 (the Indian financial year starts in April).
4. **Look the number up in code:** the question becomes a small lookup (metric, period); code fetches the cell; the model only writes the sentence.
5. **Verify before answering:** the number in the answer must match the cell, with its unit and period, and cite the page and column.

All names and numbers are made up for the demo.
