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
| `sample_data/` | A small help centre for a demo shop in 3 versions, plus `golden_set.json`. Created on the first run if missing, so you can edit it and run again |
| `output/release_report.txt` | The full release log you see in the console |
| `output/indexes/v41.json` ... | One saved index file per version (never overwritten) |
| `output/aliases.json` | Where `kb-live` points, with the full swap history |

## What it demonstrates
Treat every knowledge base update like a code release:
```
weekly update -> build new version in staging -> data checks -> golden set score
   -> worse than live?   RELEASE BLOCKED, old version stays live
   -> as good or better? canary 5% -> alias swap (kb-live -> new) -> keep old version for rollback
```

| Version | What it is |
|---|---|
| `kb_v41` | Live today |
| `kb_v42` | This week's update with two quiet mistakes: the refund policy came from a broken PDF and is empty, and an old copy of the shipping page was uploaded too |
| `kb_v43` | The same update, fixed |

## Expected output (shortened)
```
Live today: v41
Bot: [v41] You can ask for a refund within 30 days of delivery.

=== Weekly update -> building v42 in staging ===
Data checks: 2 problem(s)
  - EMPTY: 'refund_policy' has no text after parsing
  - DUPLICATE: 'shipping_old_copy' looks like a copy of 'shipping'
Golden set: live v41 = 100%, candidate v42 = 50%
  FAIL How many days do I have to ask for a refund? -> got 'shipping': Standard delivery takes 2 to 4 business days.
RELEASE BLOCKED: blocked by 2 data problem(s). v41 stays live.

=== Weekly update -> building v43 in staging ===
Data checks: all clear
Golden set: live v41 = 100%, candidate v43 = 100%
Alias swap: kb-live v41 -> v43

=== Users report a problem -> rollback ===
Rolled back kb-live to v41. v43 is kept for debugging.
```

## Inside the file
| Section | What it does |
|---|---|
| 0. Sample dataset | The demo pages and golden set, written to `sample_data/` |
| 1. Documents and chunks | Load pages, split into chunks, keep the title with each chunk |
| 2. BM25 index | Small keyword search, saved as one file per version, never overwritten |
| 3. Data checks | Empty, missing, shrinking and duplicate documents |
| 4. Golden set evaluation | Right page and right fact in the top chunk |
| 5. Release gate, canary, alias store | Compare to live, sticky 5% canary by user ID hash, atomic alias swap and rollback |
| 6. Demo | One month of weekly releases |

## Important details
- **Compare against live, not a fixed number.** The gate asks "is the new version at least as good as what users have now?"
- **Sticky canary.** Users are picked by hashing their user ID, so one user never jumps between versions.
- **Atomic alias swap.** The alias file is written to a temp file and replaced in one step.
- **Nothing is deleted.** Old index versions stay, so rollback is one pointer change.
- **Production differences.** Real systems use vector or hybrid search, hundreds of golden questions, an LLM-as-judge for answer quality, and the search engine's own aliases (for example Elasticsearch, OpenSearch or Qdrant). The release process stays the same.
- **Caching.** If you cache answers, put the index version in the cache key.

© DotNet Office. All Rights Reserved. · https://www.dotnetoffice.com/
