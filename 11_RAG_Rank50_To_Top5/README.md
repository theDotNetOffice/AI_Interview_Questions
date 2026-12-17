# Episode 11: Why the Right Document Ranks 50th in RAG | Getting It Into the Top 5

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rank50_to_top5.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rank50_to_top5.py
python test_rank50_to_top5.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/helpdesk_kb.json` | 60 chunks of a made-up IT helpdesk knowledge base: access, hardware, collaboration, finance and HR pages, plus old archived copies. Each chunk has its document title, section and heading. Created on the first run if missing |
| `sample_data/questions.json` | 8 questions written the way employees ask, each with the id of the chunk that answers it |
| `sample_data/glossary.json` | The company's words for what employees say ("shared drive" means "network storage") |
| `output/retrieval_report.txt` | The full log you see in the console |
| `output/retrieval_metrics.json` | Every question and step: the rank of the right chunk, recall at 5, recall at 50, MRR |

## What it demonstrates
"How do I get access to the shared finance drive?" The answer is in "Requesting access to network storage", but plain vector search ranks it **50th**, below laptop hard drives and finance pages. A reranker can't fix that if it only gets the top 20.

| Step | Finance drive rank | Recall@5 | Recall@50 | MRR |
|---|---|---|---|---|
| 1 Plain vector | 50 | 38% | 100% | 0.23 |
| 2 + Title and section | 25 | 38% | 100% | 0.27 |
| 3 + Glossary + hybrid | **1** | **100%** | 100% | **0.75** |

1. **Measure:** a small set of real questions, each with the right chunk. Track recall at 5, recall at 50 and MRR.
2. **Contextual chunks:** put the document title and section at the start of every chunk before indexing.
3. **Bridge the words:** expand the question with a glossary of company terms (`FIN READ`, `network storage`).
4. **Hybrid search:** BM25 keyword search plus vector search, combined with reciprocal rank fusion (Episode 7). Metadata: archived pages are left out and access questions prefer the access section.
5. **Then rerank** the top 50 (Episode 10). Fine-tuning the embedding model with hard negatives comes only if this isn't enough.

The company and its pages are made up for the demo. The vector search is a small stand-in for an embedding model: no model, no API key.

## Expected output (shortened)
```
=== Report ===
  Step                        Recall@5  Recall@50     MRR
  1 Plain vector                   38%       100%    0.23
  2 + Title and section            38%       100%    0.27
  3 + Glossary + hybrid           100%       100%    0.75
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
