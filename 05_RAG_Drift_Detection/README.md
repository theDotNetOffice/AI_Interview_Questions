# Episode 5: Why RAG Quality Drops After 3 Months With No Code Change | Detecting and Fixing Drift

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_drift_monitor.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_drift_monitor.py
python test_rag_drift_monitor.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/march/*.md` | A demo fashion store's help pages at launch. Created on the first run if missing |
| `sample_data/june/*.md` | The same knowledge base three months later: old policy versions still active, new pages (a sale, a delivery membership, a new brand) and 16 almost empty chunks from a broken PDF |
| `sample_data/golden_questions.json` | 10 questions from launch, each with the page that should be found |
| `sample_data/june_questions.json` | 5 real-style June questions about things that didn't exist in March |
| `output/drift_report.txt` | The full log you see in the console |
| `output/drift_metrics.json` | Every number, before and after the fixes |

## What it demonstrates
No code change doesn't mean no change. The documents, the questions, the embedding model and the index all drift.

| Drift | Signal in the code | Fix in the code |
|---|---|---|
| Old versions never removed | Duplicate titles | `retire_old_versions` keeps the latest version of each page |
| A new PDF template broke parsing | Almost empty chunks | `drop_near_empty` |
| New words the embedding model has never seen | Low-score questions, average top score | `KeywordIndex` (BM25) + `hybrid_search` (reciprocal rank fusion) |
| Everything above | Golden set recall@5 with an alert | Run it every night |

The embedding model is a stand-in whose vocabulary is frozen in March, like a real model that has never seen your new product names.

## Expected output (shortened)
```
=== Report: before and after ===
                                     March    June   Fixed
Golden set recall@5                   100%     70%    100%
New June questions recall@5              -      0%    100%
Duplicate titles                         0       6       0
Almost empty chunks                      0      16       0
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
