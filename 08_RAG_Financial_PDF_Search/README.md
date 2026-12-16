# Episode 8: Why Vector Search Struggles With Financial PDFs | Choosing the Right Search for RAG

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `financial_pdf_search.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python financial_pdf_search.py
python test_financial_pdf_search.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/reports/*.txt` | Text extracted from two quarterly reports of a made-up company, Demo Capital (Q1 FY25 and Q2 FY25). Each has a letter to shareholders and a segment table (revenue, EBITDA, net profit for 4 segments, last year's column on the left). Created on the first run if missing |
| `sample_data/questions.json` | 11 numeric questions, each with the exact expected answer, unit and page. One asks for a quarter that isn't in the reports, one asks for growth |
| `output/financial_report.txt` | The full log you see in the console |
| `output/financial_metrics.json` | Exact match accuracy for each method, and every answer |

## What it demonstrates
A financial PDF is a table pretending to be text. Pull out plain text and a number loses its row label and its column header. "Q2 FY24" and "Q2 FY25" look almost the same to an embedding, and words like revenue and profit are everywhere.

| Method | Exact match | Why |
|---|---|---|
| Naive chunks + vector search | 9% | the table header is lost, so the left column (last year) is read |
| Parsed rows + vector search | 45% | right row shape, but periods blur |
| Parsed rows + hybrid search (BM25 + vector) | 55% | exact period tokens help, but no filter and no short forms |
| Full pipeline | 100% | period filter, short forms, hybrid search, rerank, verify, growth in code |

The full pipeline:
1. **Parse tables into rows** that carry their own labels: `Demo Capital, Broking segment, Net profit, Q2 FY25: 412 crore (page 18)`. Brackets mean a loss.
2. **Read the period from the question** and filter on it. A quarter that isn't in the reports gets "not found", never the nearest quarter.
3. **Expand short forms** like PAT (profit after tax), then run **hybrid search** merged with reciprocal rank fusion.
4. **Rerank** the top rows (a small stand-in for a reranker model that reads the question and the row together).
5. **Copy the number exactly** with its unit and page, and **verify** that it is the number in the cited row. If not, the answer is blocked.
6. **The code does the maths:** growth is calculated from the two rows, not by the language model.

Score numeric answers by **exact match**, not similarity. Close is wrong.

In production you'd use a layout-aware PDF parser, a real embedding model, a BM25 index and a reranker model. The company and every number here are made up for the demo.

## Expected output (shortened)
```
=== Report: exact match accuracy for each method ===
  Naive chunks + vector       9%
  Rows + vector              45%
  Rows + hybrid              55%
  Full pipeline             100%
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
