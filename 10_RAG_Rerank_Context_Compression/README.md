# Episode 10: Why More Chunks Make RAG Answers Worse | Reranking and Context Compression

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rerank_compress.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rerank_compress.py
python test_rerank_compress.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/manual.json` | 50 chunks of a made-up router manual for three similar models (X100, X200, X300): reset, firmware, lights, guest Wi-Fi, passwords and more, FAQ pages, and the same safety warning repeated on five pages. Each chunk has its page. Created on the first run if missing |
| `sample_data/questions.json` | 8 questions, each with the id of the right chunk |
| `output/rerank_report.txt` | The full log you see in the console |
| `output/rerank_metrics.json` | Every question and method: rank of the right chunk, chunks sent, tokens, the order of the chunks, the answer |

## What it demonstrates
The first search found the X200 reset steps, but ranked them **10th**. Raising top k to 15 sends them, together with the X100 and X300 steps and five copies of the same warning.

| Method | Recall (right chunk sent) | Answer accuracy | Tokens per answer |
|---|---|---|---|
| Top 5 (first search) | 75% | 62% | 201 |
| Top 15 (first search) | 100% | 62% | 616 |
| Rerank + compress | 100% | **100%** | **66** |

Rerank + compress:
1. **Retrieve wide and cheap:** the first search returns the top 40. Recall at 40 is 100%.
2. **Rerank:** a stand-in for a cross-encoder reads the question and each chunk together, so it notices X200 vs X100. The right chunk moves from 10th to 1st.
3. **Keep the few above a threshold:** at most 5, and only chunks scoring at least 60% of the best one. Sometimes that's one chunk.
4. **Remove near duplicates:** five copies of a warning become one.
5. **Compress:** keep only the sentences that relate to the question, whole, so numbers and model names stay exact, and keep the page.
6. **Best chunk first,** and measure each stage on its own.

The company, the routers and the manual are made up for the demo. In production you'd use hybrid search for stage one and a real cross-encoder for stage two.

## Expected output (shortened)
```
=== Report ===
  Method                    Recall  Accuracy  Tokens
  Top 5 (first search)         75%       62%     201
  Top 15 (first search)       100%       62%     616
  Rerank + compress           100%      100%      66
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
