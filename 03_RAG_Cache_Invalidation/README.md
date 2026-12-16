# Episode 3: Why RAG Caches Serve Outdated Answers | Cache Invalidation When Documents Change

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_cache_invalidation.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_cache_invalidation.py
python test_rag_cache_invalidation.py     # 7 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/bank_pages.json` | A demo bank's 3 pages (FD rates, savings charges, home loans), each with a version. Created on the first run if missing, so you can edit it and run again |
| `sample_data/changes.json` | One change at 10:00: the one-year FD rate goes from 7.10% to 6.90% (fd-rates v4 → v5) |
| `output/cache_report.txt` | The full log you see in the console |
| `output/cache_state.json` | What is left in the cache, with each answer's sources and versions |

## What it demonstrates
Cache invalidation in RAG is a **dependency problem**: every cached answer must remember which documents, and which versions, it was built from.

| Problem | Fix in the code |
|---|---|
| The cache only knows the question | `put` stores the answer's **sources with versions** (`fd-rates v4`) |
| Nobody knows which answers to delete | **Dependency index** `doc_id → entries`; `invalidate_document` deletes exactly those |
| Change events can be lost or late | `get` **validates on read**: any version mismatch is a miss |
| A slow request writes an old answer back | `safe_put` refuses an answer built from an old version |
| Personal answers in a shared cache | Every entry has a **scope** (public, user, role) |
| Naive cache | Same semantic matching, only a 24 hour expiry, for comparison |

## Expected output (shortened)
```
=== 10:00  The bank revises the one-year FD rate ===
  10:00:00  fd-rates  v4 -> v5
  Naive cache: does nothing (waits for the 24 hour expiry)
  Fixed cache: invalidated 1 entry, kept 2

=== 10:00:03  The slow request finishes ===
  It used fd-rates v4; current is v5. safe_put: REFUSED (would write an old answer back)

=== 10:10  A customer asks in different words ===
Q: What interest do I get on a one-year FD?
   Naive: One-year fixed deposit rate: 7.10% per year.  (cache hit, WRONG)
   Fixed: One-year fixed deposit rate: 6.90% per year.  (miss -> searched again)
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
