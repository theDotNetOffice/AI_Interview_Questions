# Episode 1: Why Weekly Knowledge Base Updates Break RAG Systems | How to Ship Updates Safely

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_safe_kb_updates.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_safe_kb_updates.py
python test_rag_safe_kb_updates.py     # 7 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/` | A small help centre for a demo shop as 3 weekly indexes, plus `golden_set.json`. Created on the first run if missing, so you can edit it and run again |
| `output/release_report.txt` | The full release log you see in the console |
| `output/indexes/w10.json` ... | One saved index file per version (never overwritten) |
| `output/aliases.json` | Where `kb-live` points, with the full swap history |

## What it demonstrates
No update reaches users until it passes three gates, and every update can be undone:
```
this week's documents -> build a new index next to the live one
   Gate 1  Is the data clean?          empty, missing or duplicate pages
   Gate 2  Are the answers still right? golden set score, compared to the live index
   Gate 3  Do real users agree?        10% of users try it first
   all three passed -> move the kb-live pointer, keep last week's index
   any gate failed  -> users keep the index they already have
```

| Index | What it is |
|---|---|
| `kb_w10` | Week 10, live today |
| `kb_w11` | Week 11 with two quiet mistakes: the refund policy came from a broken PDF and is empty, and an old copy of the shipping page was uploaded too |
| `kb_w11_fixed` | The same week 11 update, with both mistakes corrected |

## Expected output (shortened)
```
Live today: w10
Bot: [w10] You can ask for a refund within 30 days of delivery.

=== New weekly index: w11 (users still read w10) ===
Gate 1, clean data: 2 problem(s)
  - EMPTY: 'refund_policy' has no text after parsing
  - DUPLICATE: 'shipping_old_copy' looks like a copy of 'shipping'
Gate 2, right answers: live w10 = 100%, candidate w11 = 50%
  FAIL How many days do I have to ask for a refund? -> got 'shipping': Standard delivery takes 2 to 4 business days.
STOPPED: blocked by 2 data problem(s). Users keep w10.

=== New weekly index: w11_fixed (users still read w10) ===
Gate 1, clean data: all clear
Gate 2, right answers: live w10 = 100%, candidate w11_fixed = 100%
Gate 3, real users: 1031 of 10,000 (10.3%) try w11_fixed first
All three gates passed. kb-live: w10 -> w11_fixed

=== Users report a problem: undo ===
kb-live points to w10 again. w11_fixed is kept for debugging.
```

## Inside the file
| Section | What it does |
|---|---|
| 0. Sample dataset | The demo pages and golden set, written to `sample_data/` |
| 1. Documents and chunks | Load pages, split into chunks, keep the title with each chunk |
| 2. BM25 index | Small keyword search, saved as one file per version, never overwritten |
| 3. Data checks | Empty, missing, shrinking and duplicate documents |
| 4. Golden set evaluation | Right page and right fact in the top chunk |
| 5. Three gates, and a pointer that can always go back | Compare to live, the same 10% of users every time (user ID hash), atomic pointer change and undo |
| 6. Demo | A bad week 11, the corrected week 11, then an undo |

## Important details
- **Compare against live, not a fixed number.** Gate 2 asks "is the new index at least as good as what users have now?"
- **Sticky canary.** Users are picked by hashing their user ID, so one user never jumps between versions.
- **Atomic alias swap.** The alias file is written to a temp file and replaced in one step.
- **Nothing is deleted.** Old index versions stay, so rollback is one pointer change.
- **Production differences.** Real systems use vector or hybrid search, hundreds of golden questions, an LLM-as-judge for answer quality, and the search engine's own aliases (for example Elasticsearch, OpenSearch or Qdrant). The three gates stay the same.
- **Caching.** If you cache answers, put the index version in the cache key.

© DotNet Office. All Rights Reserved. · https://www.dotnetoffice.com/
