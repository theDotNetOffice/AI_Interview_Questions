# Episode 7: Why Vector Search Confuses Order #1766 and #1767 | Exact Match With Hybrid Search

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `hybrid_exact_id_search.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python hybrid_exact_id_search.py
python test_hybrid_exact_id_search.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/notes/*.txt` | 17 support notes from a demo shop: orders one digit apart (#1765, #1766, #1767, #1768, #1776, #1667, #1676), error codes (ERR-4012, ERR-4013, ERR-4021, ERR-4102) and policy pages. Created on the first run if missing |
| `sample_data/questions.json` | 15 test questions, each with the note that should answer it. 9 have an ID, 6 are asked in plain words |
| `output/hybrid_report.txt` | The full log you see in the console |
| `output/hybrid_metrics.json` | Accuracy for each method, and every answer |

## What it demonstrates
Vector search finds meaning. It doesn't check characters. The ID carries almost no meaning, so "order #1766" and "order #1767" get nearly the same vector.

| Method | ID questions | Plain-word questions | Why |
|---|---|---|---|
| Vector only | often the neighbouring order | right | meaning, not characters |
| Keyword only (BM25) | right | often nothing | exact tokens, no meaning |
| Hybrid (reciprocal rank fusion) | better, not always | right | merges both lists |
| Hybrid + ID filter | right, and "not found" for a missing ID | right | exact lookup for IDs |

Three details make it work:
- the keyword tokenizer keeps `#1766` and `ERR-4012` as whole tokens
- IDs are stored as metadata on each note, so the search can filter on them exactly
- when no note has the ID, it says so (and offers IDs one digit away) instead of answering from the closest one

The "embedding" is a small stand-in that behaves like a real one: words map to meanings, and numbers are split into small pieces with little weight. In production you'd use a real embedding model and a real BM25 index (for example in OpenSearch, Elasticsearch or a vector database with hybrid search).

## Expected output (shortened)
```
=== Report: accuracy for each method ===
                             Vector only   Keyword only (BM25)          Hybrid (RRF)    Hybrid + ID filter
ID questions                         33%                   89%                   56%                  100%
Normal questions                    100%                   33%                  100%                  100%
All questions                        60%                   67%                   73%                  100%
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
