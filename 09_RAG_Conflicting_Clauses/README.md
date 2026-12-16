# Episode 9: Why RAG Gets Confused by Conflicting Documents | Handling Contradicting Clauses

DotNet Office · AI Interview Masterclass

## Run it in 10 seconds
1. Download `conflicting_clauses.py` (or clone the repo).
2. Open it in **VS Code** or **PyCharm** and press **Run**.

That's all. No `pip install`, no API key, no setup. Python 3.9 or newer, standard library only.

From a terminal it's the same:
```bash
python conflicting_clauses.py
python test_conflicting_clauses.py     # 8 tests
```

## What you get
| Path | What it is |
|---|---|
| `sample_data/documents.json` | 7 contract documents of a made-up company with its vendor, Swift Logistics: an old (superseded) master agreement, the current master agreement, a signed amendment, a cold chain schedule, an unsigned draft amendment, a data processing addendum and a vendor security policy that contradict each other. Each document has metadata: type, status, effective date, scope, and what it amends. Created on the first run if missing |
| `sample_data/questions.json` | 8 questions, each with the expected answer or the expected conflict |
| `output/conflict_report.txt` | The full log you see in the console |
| `output/conflict_log.json` | Every conflict found, the rule applied and the winner, plus the indexing-time scan |

## What it demonstrates
When two retrieved chunks disagree, a plain RAG bot picks one and says nothing about the other.

| Method | Correct | Conflicts flagged | Silent wrong answers |
|---|---|---|---|
| Naive RAG (top chunk) | 4/8 | 0/5 | 4 |
| Newest document wins | 4/8 | 0/5 | 4 |
| Conflict handler | 8/8 | 5/5 | **0** |

The conflict handler:
1. **Metadata at indexing time:** type, status, effective date, scope, and which clauses a document changes.
2. **Filter before search:** drafts and superseded documents are out; a schedule only counts when the question is about its scope.
3. **Detect conflicts:** group chunks by clause topic and compare the values (days, percentages, amounts).
4. **Resolve with precedence rules in code:** amendment over the master agreement for the clauses it amends, schedule over general terms, later signed date wins. A contract's own order of precedence clause would go first.
5. **Decide what to show:** the winning clause with its source and the clause it replaces, or, when no rule decides, both clauses side by side with a note to check with legal.

It also logs every conflict for the document owners, and scans the whole knowledge base at indexing time so conflicts are fixed before a user sees them.

The company, the vendor and every clause are made up for the demo. In production you'd use your own hybrid search and rules agreed with your legal team.

## Expected output (shortened)
```
=== Report ===
  Method                    Correct  Flagged  Silent wrong
  Naive RAG (top chunk)         4/8      0/5             4
  Newest document wins          4/8      0/5             4
  Conflict handler              8/8      5/5             0
```

© DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
