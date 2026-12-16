# Episode 6: Why RAG Chatbots Fail on Follow-Up Questions | Query Rewriting With Chat History

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `rag_followup_rewrite.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python rag_followup_rewrite.py
python test_rag_followup_rewrite.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/policies/*.md` | 30 HR policy pages from a demo company (leave, pay, IT, travel, benefits). Created on the first run if missing |
| `sample_data/conversations.json` | 5 short chats. Every message has the page that should be found, and is marked as a follow-up or a new question |
| `output/followup_report.txt` | The full log you see in the console |
| `output/followup_metrics.json` | Recall for each strategy, and every query the search received |

## What it demonstrates
The language model remembers the chat. The search doesn't. "Can I split it?" reaches the search with no topic in it.

| Strategy | What the search receives | Problem |
|---|---|---|
| Last message only | `Can I split it?` | "it" means nothing, so it finds the split shift policy |
| Whole chat glued | every earlier turn + the new message | old topics pull old pages when the chat changes topic |
| Rewrite, then search | `Can I split the paternity leave?` | none in this demo: a standalone question |

The rewriter (`rewrite`) uses the recent turns, including the bot's answers. It replaces words like *it* and *that* with the topic, fills in *what about* questions, takes *the second option* from the bot's last answer, and leaves a standalone question unchanged. In production this is a small, fast language model with a prompt like `REWRITE_PROMPT`; here it's a rule-based stand-in, so the demo runs offline.

## Expected output (shortened)
```
=== Report: recall@5 for each strategy ===
                                 Last message only        Whole chat glued    Rewrite, then search
Follow-ups                                     33%                     89%                    100%
New questions                                 100%                     80%                    100%
All messages                                   57%                     86%                    100%
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
