# Episode 2: Why Your RAG Gives Stale Answers When Data Changes Every Hour | Keeping Retrieval Fresh

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_fresh_retrieval.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_fresh_retrieval.py
python test_rag_fresh_retrieval.py     # 7 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/catalog_0900.json` | A demo shop's 6 pages at 9 AM. Created on the first run if missing, so you can edit it and run again |
| `sample_data/changes.json` | What the source changed on sale day: a price cut, a new return window, an expired offer, and two "touched" pages with the same content |
| `output/freshness_report.txt` | The full log you see in the console |
| `output/fresh_index.json` | The final index: the current version of every document |

## What it demonstrates
Staleness hides in five layers. Each one has a fix:

| Layer | Stale because | Fix in the code |
|---|---|---|
| Ingestion | Re-reads everything, changes queue up | Change feed with a **watermark** + **content hash** skip |
| Index | New chunks added, old ones stay | `upsert_document`: write new version → flip pointer → delete old |
| Deletes | Removed pages stay searchable | `delete_document` on a **tombstone** |
| Cache | Answer cached by question text only | `VersionedCache`: key includes the document **version** |
| Measurement | Nobody knows it's stale | **Freshness lag**: source change → searchable, with a 5 minute target |

## Expected output (shortened)
```
=== 11:10  Same three questions to both pipelines ===
Q: What is the price of the wireless earbuds?
   Naive: Wireless earbuds: Price of the wireless earbuds: Rs 1,999.
   Fresh: Wireless earbuds: Sale price of the wireless earbuds: Rs 1,499.
Q: What is the return window?
   Naive: Return policy: Return window: 10 days from delivery.
   Fresh: Return policy: Return window for sale orders: 7 days from delivery.
Q: Is the FESTIVE10 offer valid?
   Naive: FESTIVE10 offer: Use code FESTIVE10 to get 10% off. The FESTIVE10 offer is valid today.
   Fresh: FESTIVE10 has ended. It was removed at 11:00:10.

Worst freshness lag: 1m 50s (festive10_offer), inside the 5 minute target
Re-indexed 3 of 6 documents: earbuds, return_policy, festive10_offer
Skipped by the hash check (same content): smartwatch, power_bank
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
