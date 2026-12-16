"""
DotNet Office - AI Interview Masterclass - Episode 9
Why RAG Gets Confused by Conflicting Documents | Handling Contradicting Clauses

A contract was amended: the notice period went from 30 days to 60 days. Both documents are in
the knowledge base, both are retrieved, and a plain RAG bot picks one without a word about
the other. This file compares three ways to answer contract questions:
  1. naive RAG: search, take the top chunk, answer from it
  2. "newest document wins": the weak fix
  3. the conflict handler: metadata filter, conflict detection, precedence rules in code,
     and both clauses side by side when no rule can decide
and counts the answers that are right, the conflicts that are flagged, and the SILENT WRONG
answers: wrong, with no warning. That last number should be zero.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python conflicting_clauses.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/conflict_report.txt     the full log you see in the console
        output/conflict_log.json       every conflict found, the rule applied and the winner

The company, the vendor and every clause are made up for the demo. The search is a small
BM25 keyword search; in production you'd use your own hybrid search.

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
TOP_K = 5
CONFLICT = "CONFLICT"


# =============================================================================
# 0. Sample dataset: contract documents with metadata, and test questions
# =============================================================================
# Every document carries the facts the model can't guess: its type, its status, when it
# takes effect, what it covers, and which document and clauses it changes.
DOCUMENTS = [
    {"doc": "msa_2021", "title": "Master Services Agreement (2021)", "type": "master", "status": "superseded",
     "effective": "2021-04-01", "scope": "all", "amends": None, "clauses": [
         ("liability cap", "Liability cap: the liability of Swift Logistics is capped at 50% of fees.")]},
    {"doc": "msa_2023", "title": "Master Services Agreement (2023)", "type": "master", "status": "signed",
     "effective": "2023-04-01", "scope": "all", "amends": None, "clauses": [
         ("notice period", "Termination: either party may end this agreement with Swift Logistics by giving "
                           "30 days' written notice."),
         ("liability cap", "Liability is capped at 100% of the fees paid in the last 12 months."),
         ("payment terms", "Invoices from Swift Logistics are paid within 45 days of receipt."),
         ("late delivery penalty", "If a delivery is late, the penalty is 2% of the order value for each late week.")]},
    {"doc": "amendment_1_2025", "title": "Amendment No. 1 (March 2025)", "type": "amendment", "status": "signed",
     "effective": "2025-03-01", "scope": "all", "amends": ("msa_2023", ["notice period"]), "clauses": [
         ("notice period", "Clause 12 is changed: the notice period is now 60 days' written notice.")]},
    {"doc": "schedule_b_cold_chain", "title": "Schedule B: cold chain service", "type": "schedule",
     "status": "signed", "effective": "2023-06-01", "scope": "cold chain", "amends": None, "clauses": [
         ("late delivery penalty", "For cold chain deliveries, if a delivery is late, the penalty is 5% of the "
                                   "order value for each late week.")]},
    {"doc": "draft_amendment_2", "title": "Draft Amendment No. 2 (never signed)", "type": "amendment",
     "status": "draft", "effective": "2026-01-01", "scope": "all", "amends": ("msa_2023", ["payment terms"]),
     "clauses": [("payment terms", "Draft: invoices are paid within 15 days.")]},
    {"doc": "data_addendum_2024", "title": "Data Processing Addendum (2024)", "type": "addendum", "status": "signed",
     "effective": "2024-06-01", "scope": "all", "amends": None, "clauses": [
         ("data retention", "Swift Logistics keeps our customer data for 90 days after the contract ends.")]},
    {"doc": "vendor_security_policy", "title": "Vendor Security Policy (2024)", "type": "policy",
     "status": "signed", "effective": "2024-06-01", "scope": "all", "amends": None, "clauses": [
         ("data retention", "Vendors must delete customer data within 30 days after the contract ends.")]},
]

# (question, expected answer, a conflict the bot must deal with?)
QUESTIONS = [
    ("How much notice must we give to end the Swift contract?", "60 days", True),
    ("What is the notice period to terminate the agreement?", "60 days", True),
    ("Within how many days are Swift Logistics invoices paid?", "45 days", False),
    ("What is the liability cap for Swift Logistics?", "100%", False),
    ("What is the late delivery penalty?", "2%", False),
    ("What is the late delivery penalty for cold chain deliveries?", "5%", True),
    ("How long is customer data kept after the contract ends?", CONFLICT, True),
    ("When must customer data be deleted after the contract ends?", CONFLICT, True),
]


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the documents and the test questions, if they aren't there yet."""
    if folder.exists():
        return
    folder.mkdir(parents=True)
    (folder / "documents.json").write_text(json.dumps(DOCUMENTS, indent=2), encoding="utf-8")
    qs = [{"question": q, "answer": a, "conflict": c} for q, a, c in QUESTIONS]
    (folder / "questions.json").write_text(json.dumps(qs, indent=2), encoding="utf-8")


def load_chunks(path: Path) -> List[dict]:
    """One chunk per clause. Each chunk keeps its document's metadata."""
    chunks = []
    for d in json.loads(path.read_text(encoding="utf-8")):
        for i, (topic, text) in enumerate(d["clauses"]):
            meta = {k: v for k, v in d.items() if k != "clauses"}
            chunks.append({"name": f"{d['doc']}#{i + 1}", "topic": topic, "text": text, **meta})
    return chunks


def load_questions(path: Path) -> List[Tuple[str, str, bool]]:
    return [(q["question"], q["answer"], q["conflict"]) for q in json.loads(path.read_text(encoding="utf-8"))]


# =============================================================================
# 1. Search: a small BM25 keyword search
# =============================================================================
STOP = set("a an the and or of to is are be it in was what how much did does do for by our we this that "
           "we us any".split())


def tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z]+|\d+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: List[dict], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.toks = [tokens(d["text"]) for d in docs]
        self.avg = sum(map(len, self.toks)) / len(docs)
        df = Counter(t for ts in self.toks for t in set(ts))
        self.idf = {t: math.log(1 + (len(docs) - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = TOP_K) -> List[dict]:
        q = tokens(query)
        scored = []
        for d, toks in zip(self.docs, self.toks):
            tf = Counter(toks)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * len(toks) / self.avg)) for t in q if t in tf)
            if s > 0:
                scored.append((s, d))
        return [d for s, d in sorted(scored, key=lambda x: -x[0])[:k]]


# =============================================================================
# 2. Naive RAG: search, take the top chunk, answer from it
# =============================================================================
VALUE = re.compile(r"(\d+(?:\.\d+)?)\s*(%|days?\b)|Rs\s*([\d,]+)", re.I)


def value_of(text: str) -> Optional[str]:
    """Pull out the key value: days, a percentage or an amount."""
    m = VALUE.search(text)
    if not m:
        return None
    if m.group(3):
        return "Rs " + m.group(3)
    return m.group(1) + ("%" if m.group(2) == "%" else " days")


def naive_answer(search: BM25, q: str) -> dict:
    top = search.search(q, k=1)
    if not top:
        return {"answer": "NOT FOUND", "source": "-", "warning": False}
    return {"answer": value_of(top[0]["text"]), "source": top[0]["doc"], "warning": False}


def newest_wins(search: BM25, q: str) -> dict:
    """The weak fix: among the chunks on the topic, trust the latest date. Drafts included."""
    topic = topic_of(q)
    found = [c for c in search.search(q) if c["topic"] == topic]
    if not found:
        return {"answer": "NOT FOUND", "source": "-", "warning": False}
    c = max(found, key=lambda c: c["effective"])
    return {"answer": value_of(c["text"]), "source": c["doc"], "warning": False}


# =============================================================================
# 3. Filter before search: drafts and superseded documents out, scope must match
# =============================================================================
TOPICS = {"notice period": ["notice", "terminate", "end"], "liability cap": ["liability"],
          "payment terms": ["invoices", "paid", "payment"], "late delivery penalty": ["late", "penalty"],
          "data retention": ["data", "deleted", "keep"]}


def topic_of(question: str) -> Optional[str]:
    q = set(tokens(question))
    best = max(TOPICS, key=lambda t: len(q & set(TOPICS[t])))
    return best if q & set(TOPICS[best]) else None


def in_force(chunk: dict, question: str) -> bool:
    """Only signed documents, and a narrow scope only when the question is about it."""
    if chunk["status"] != "signed":
        return False
    return chunk["scope"] == "all" or chunk["scope"] in question.lower()


# =============================================================================
# 4. Detect conflicts: same clause topic, different values
# =============================================================================
def detect_conflict(chunks: List[dict], topic: str) -> List[dict]:
    """Group by clause topic and compare the values. Two or more values means a conflict."""
    same_topic = [c for c in chunks if c["topic"] == topic]
    values = {value_of(c["text"]) for c in same_topic}
    return same_topic if len(values) > 1 else []


# =============================================================================
# 5. Precedence rules: written with the legal team, applied in code, never by the model
# =============================================================================
def amendment_over_master(a: dict, b: dict) -> bool:
    return a["type"] == "amendment" and bool(a["amends"]) and a["amends"][0] == b["doc"] \
        and a["topic"] in a["amends"][1]


def schedule_over_general(a: dict, b: dict) -> bool:
    return a["type"] == "schedule" and b["scope"] == "all"


def later_signed_wins(a: dict, b: dict) -> bool:
    return a["type"] == b["type"] and a["effective"] > b["effective"]


# The contract's own order of precedence clause would go first in this list.
RULES = [("amendment over master", amendment_over_master),
         ("schedule over general terms", schedule_over_general),
         ("later signed date wins", later_signed_wins)]


def resolve(conflict: List[dict]) -> Tuple[Optional[dict], Optional[str]]:
    """A chunk wins if, for every other chunk, some rule says it beats that chunk."""
    for a in conflict:
        rule_used = None
        for b in conflict:
            if a is b or value_of(a["text"]) == value_of(b["text"]):
                continue
            rule_used = next((name for name, beats in RULES if beats(a, b)), None)
            if not rule_used:
                break
        else:
            return a, rule_used
    return None, None


# =============================================================================
# 6. The conflict handler: filter, search, detect, resolve, decide what to show
# =============================================================================
def handle(search: BM25, q: str, log: List[dict]) -> dict:
    topic = topic_of(q)
    found = [c for c in search.search(q) if in_force(c, q) and c["topic"] == topic]
    if not found:
        return {"answer": "NOT FOUND", "source": "-", "warning": False}
    conflict = detect_conflict(found, topic)
    if not conflict:
        return {"answer": value_of(found[0]["text"]), "source": found[0]["doc"], "warning": False}
    winner, rule = resolve(conflict)
    loser = [c for c in conflict if c is not winner]
    entry = {"question": q, "topic": topic, "clauses": [(c["doc"], value_of(c["text"])) for c in conflict],
             "rule": rule or "no rule decides", "winner": winner["doc"] if winner else None}
    log.append(entry)
    if winner:
        note = f"replaces {value_of(loser[0]['text'])} in {loser[0]['title']}"
        return {"answer": value_of(winner["text"]), "source": winner["doc"], "warning": True,
                "note": f"from {winner['title']} ({rule}), {note}"}
    sides = " vs ".join(f"{value_of(c['text'])} ({c['title']})" for c in conflict)
    return {"answer": CONFLICT, "source": "both", "warning": True,
            "note": f"{sides}: they conflict, check with legal"}


def scan_knowledge_base(chunks: List[dict]) -> List[dict]:
    """Indexing-time check: find conflicts before any user asks, and send them to the owners."""
    found = []
    signed = [c for c in chunks if c["status"] == "signed"]
    for topic in TOPICS:
        for scope in sorted({c["scope"] for c in signed}):
            group = [c for c in signed if c["topic"] == topic and c["scope"] in ("all", scope)]
            conflict = detect_conflict(group, topic)
            if conflict:
                winner, rule = resolve(conflict)
                found.append({"topic": topic, "scope": scope, "rule": rule or "UNRESOLVED",
                              "winner": winner["doc"] if winner else None})
    unique = []
    for f in found:                    # a conflict seen in every scope is listed once
        if not any((u["topic"], u["rule"], u["winner"]) == (f["topic"], f["rule"], f["winner"]) for u in unique):
            unique.append(f)
    return unique


# =============================================================================
# 7. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


def evaluate(results: List[dict]) -> Dict[str, int]:
    return {"correct": sum(r["ok"] for r in results),
            "flagged": sum(r["warning"] for r in results if r["conflict"]),
            "silent_wrong": sum((not r["ok"]) and (not r["warning"]) for r in results)}


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    chunks = load_chunks(DATA_DIR / "documents.json")
    questions = load_questions(DATA_DIR / "questions.json")
    search = BM25(chunks)
    say(f"Documents: {len({c['doc'] for c in chunks})} (demo contract with Swift Logistics). "
        f"Clauses: {len(chunks)}. Questions: {len(questions)}.")
    say(f"A clause with metadata: {chunks[1]['doc']} | {chunks[1]['type']} | {chunks[1]['status']} | "
        f"{chunks[1]['effective']} | {chunks[1]['topic']}")

    log: List[dict] = []
    methods = [("Naive RAG (top chunk)", lambda q: naive_answer(search, q)),
               ("Newest document wins", lambda q: newest_wins(search, q)),
               ("Conflict handler", lambda q: handle(search, q, log))]
    summary = {}
    for name, fn in methods:
        log.clear()
        say()
        say(f"=== {name} ===")
        results = []
        for q, want, conflict in questions:
            r = fn(q)
            r.update(question=q, want=want, conflict=conflict, ok=r["answer"] == want)
            results.append(r)
            mark = "OK    " if r["ok"] else ("SILENT" if not r["warning"] else "MISS  ")
            say(f"  {mark} {q:<62} -> {str(r['answer']):<9} from {r['source']:<22} wanted {want}")
            if r.get("note"):
                say(f"           {r['note']}")
        summary[name] = evaluate(results)
        s = summary[name]
        say(f"  Correct: {s['correct']}/{len(questions)}   Conflicts flagged: {s['flagged']}/"
            f"{sum(c for _, _, c in questions)}   Silent wrong answers: {s['silent_wrong']}")

    say()
    say("=== Conflicts the handler found (logged for the document owners) ===")
    seen = set()
    for e in log:
        key = (e["topic"], frozenset(d for d, _ in e["clauses"]))
        if key in seen:
            continue
        seen.add(key)
        clauses = " vs ".join(f"{v} ({d})" for d, v in sorted(e["clauses"]))
        say(f"  {e['topic']}: {clauses}")
        say(f"      rule: {e['rule']}  ->  winner: {e['winner'] or 'none, sent for legal review'}")

    say()
    say("=== Indexing-time scan: conflicts in the knowledge base ===")
    scan = scan_knowledge_base(chunks)
    for f in scan:
        say(f"  {f['topic']:<22} scope: {f['scope']:<11} {f['rule']:<29} {f['winner'] or 'send to document owners'}")

    say()
    say("=== Report ===")
    say(f"  {'Method':<24} {'Correct':>8} {'Flagged':>8} {'Silent wrong':>13}")
    for name, s in summary.items():
        say(f"  {name:<24} {s['correct']:>6}/{len(questions)} {s['flagged']:>6}/{sum(c for _, _, c in questions)}"
            f" {s['silent_wrong']:>13}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "conflict_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "conflict_log.json").write_text(json.dumps({"query_time": log, "index_time": scan,
                                                              "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'conflict_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
