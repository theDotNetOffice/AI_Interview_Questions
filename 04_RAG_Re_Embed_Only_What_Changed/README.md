# Episode 4: Why Your Embedding Bill Hits $20K a Month | Re-Embed Only What Changed

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_reembed_only_changes.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_reembed_only_changes.py
python test_rag_reembed_only_changes.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/day1/*.md` | A demo company's help-centre pages (returns, shipping, payments, warranty, gift cards). Created on the first run if missing |
| `sample_data/day2/*.md` | The next day: one paragraph edited, one page added (exchanges), one page removed (gift cards) |
| `output/embedding_report.txt` | The full log you see in the console, with tokens and demo cost per run |
| `output/vector_store.json` | The chunks left in the index, with their cache keys |

## What it demonstrates
An embedding depends only on the **model** and the **exact text**. Same model, same text, same vector, so you never pay for it twice.

| Problem | Fix in the code |
|---|---|
| The pipeline has no memory | Embedding cache keyed by `hash(model name + model version + cleaned text)` |
| Every page is re-chunked every night | `sync_document` compares a **whole-page hash** first and skips unchanged pages |
| One inserted sentence shifts every chunk | `chunk_by_headings` splits at headings and paragraphs, with **stable IDs** (`returns#refund-time`) |
| Old text stays searchable | Vectors for removed chunks and pages are **deleted** |
| Two models mixed in one index | The model version is in the key; an upgrade is a **planned rebuild** into a new index, then an alias swap |
| Naive pipeline | Re-embeds every chunk on every run, for comparison |

The price in the report is a made-up demo price, only there to compare runs.

## Expected output (shortened)
```
=== Day 2: one paragraph edited, one page added, one page removed ===
Naive pipeline: embedded 13 chunks again
Our pipeline:   skipped 3 unchanged pages, embedded 3 chunks, deleted 2 vectors

=== The shift problem: one sentence added near the top of 'shipping' ===
Fixed-size windows : 4 of 4 chunks changed and were re-embedded
Heading-based     : 1 of 4 chunks changed and were re-embedded
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
