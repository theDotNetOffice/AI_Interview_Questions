"""
DotNet Office - AI Interview Masterclass - Episode 7
Why Vector Search Confuses Order #4822 and #4828 | Exact Match With Hybrid Search

Vector search finds meaning. It doesn't check characters. An order number carries
almost no meaning, so "order #4822" and "order #4828" get nearly the same vector.
This file compares four ways to search a support knowledge base:
  1. vector search only
  2. keyword search only (BM25, with a tokenizer that keeps IDs whole)
  3. hybrid search: both lists merged with reciprocal rank fusion
  4. hybrid search plus an exact ID filter, with "not found" when no note has the ID
and measures each one on ID questions and on normal questions.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python hybrid_exact_id_search.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/hybrid_report.txt     the full log you see in the console
        output/hybrid_metrics.json   every number, and every answer

The "embedding" here is a small stand-in that behaves like a real one: words map to
meanings, and numbers are split into small pieces that carry little weight.

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
TOP_K = 10
RRF_K = 60                      # reciprocal rank fusion: score = 1 / (60 + rank)
NOT_FOUND = "NOT FOUND"


# =============================================================================
# 0. Sample dataset: support notes with close order numbers, error codes, policies
# =============================================================================
NOTES = {
    # order notes: the IDs are one digit apart on purpose
    "order-4822": "Order #4822, wireless earbuds. Shipped on Monday, now stuck at the Pune warehouse "
                  "for a stock check.",
    "order-4828": "Order #4828, phone case. Delivered yesterday and signed for by the customer.",
    "order-4882": "Order #4882, smart watch. Out for delivery today, on time.",
    "order-4282": "Order #4282, laptop stand. Cancelled at the customer's request. Refund sent to the card.",
    "order-4228": "Order #4228, running shoes. Shipped, so it can't be cancelled. "
                  "The customer can return it after delivery.",
    "order-4825": "Order #4825, desk lamp. Packed today. It ships tomorrow and arrives in 4 days.",
    "order-4823": "Order #4823, water bottle. Delivered last week. No refund or return requested.",
    # error codes: also one digit apart
    "err-4012": "Error ERR-4012: the payment gateway timed out before the bank replied. "
                "Nothing was charged. Try again after 2 minutes.",
    "err-4021": "Error ERR-4021: the card was declined by the bank. Use another card or UPI.",
    "err-4102": "Error ERR-4102: the UPI request expired because it wasn't approved in the app in time.",
    "err-4013": "Error ERR-4013: the payment gateway is down for planned maintenance at night.",
    # policy pages: no IDs, asked in many different words
    "dispatch": "Dispatch: we send you an SMS with a tracking link as soon as your order is shipped.",
    "delivery-times": "Delivery times: delivery takes 3 to 5 working days after the order is shipped.",
    "refund-damaged": "Damaged products: if a product arrives damaged, ask for a refund within 7 days "
                      "with a photo. The refund reaches your card in 5 days.",
    "exchange": "Exchanges: you can exchange a product for another size or colour within 15 days.",
    "payment-options": "Payment options: we accept UPI, credit cards, debit cards and net banking.",
    "cod": "Cash on delivery: hand over cash when the order reaches you, for orders under 5,000 rupees.",
}

# (question, the note that should answer it, kind). kind "id" has an order number or error code.
ID, OPEN = "id", "open"
QUESTIONS = [
    ("Has order #4822 been delivered?", "order-4822", ID),
    ("Where is order #4828 right now?", "order-4828", ID),
    ("Is order #4882 delayed?", "order-4882", ID),
    ("Can I cancel order #4228?", "order-4228", ID),
    ("When will order #4825 arrive?", "order-4825", ID),
    ("Was a refund issued for order #4823?", "order-4823", ID),
    ("My payment failed with ERR-4012, what happened?", "err-4012", ID),
    ("What does ERR-4102 mean?", "err-4102", ID),
    ("Where is my order #4899?", NOT_FOUND, ID),
    ("How will I know when my parcel has left?", "dispatch", OPEN),
    ("How long until the courier brings my package?", "delivery-times", OPEN),
    ("Can I get my money back for a broken item?", "refund-damaged", OPEN),
    ("Can I swap my shoes for a bigger size?", "exchange", OPEN),
    ("Can I pay with Google Pay?", "payment-options", OPEN),
    ("Can I pay the delivery person in cash?", "cod", OPEN),
]


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the notes and the test questions, if they aren't there yet."""
    if folder.exists():
        return
    (folder / "notes").mkdir(parents=True)
    for name, text in NOTES.items():
        (folder / "notes" / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    qs = [{"question": q, "answer": a, "kind": k} for q, a, k in QUESTIONS]
    (folder / "questions.json").write_text(json.dumps(qs, indent=2), encoding="utf-8")


def load_docs(folder: Path) -> List[dict]:
    docs = []
    for p in sorted(folder.glob("*.txt")):
        text = p.read_text(encoding="utf-8").strip()
        docs.append({"name": p.stem, "text": text, "ids": find_ids(text)})   # IDs as metadata
    return docs


def load_questions(path: Path) -> List[Tuple[str, str, str]]:
    return [(q["question"], q["answer"], q["kind"]) for q in json.loads(path.read_text(encoding="utf-8"))]


# =============================================================================
# 1. Vector search: the stand-in embedding (meaning, not characters)
# =============================================================================
MEANING = {
    "order": "order", "parcel": "order", "package": "order", "item": "product", "product": "product",
    "shipped": "ship", "ships": "ship", "left": "ship", "send": "ship", "dispatch": "ship",
    "delivered": "deliver", "delivery": "deliver", "arrive": "deliver", "arrives": "deliver",
    "brings": "deliver", "courier": "deliver",
    "stuck": "delay", "delayed": "delay", "late": "delay", "long": "time", "days": "time", "when": "time",
    "warehouse": "warehouse", "where": "place", "now": "place",
    "refund": "refund", "money": "refund", "back": "refund", "return": "refund",
    "cancel": "cancel", "cancelled": "cancel",
    "damaged": "damage", "broken": "damage",
    "exchange": "exchange", "swap": "exchange", "size": "size", "bigger": "size",
    "pay": "pay", "payment": "pay", "upi": "upi", "google": "upi",
    "declined": "decline", "failed": "decline",
    "cash": "cash", "know": "notify", "sms": "notify", "tracking": "notify",
    "error": "error", "mean": "error", "happened": "error",
    "card": "card", "bank": "card", "gateway": "gateway", "timed": "timeout", "expired": "timeout",
}
NUMBER_PIECE_WEIGHT = 0.15      # an ID carries almost no meaning


def embed_tokens(text: str) -> List[Tuple[str, float]]:
    """Like a real tokenizer + embedding: words become meanings, numbers become small pieces."""
    out = []
    for tok in re.findall(r"[a-z]+|\d+", text.lower()):
        if tok.isdigit():                              # 4822 -> "48", "22": the ID is split up
            out += [("#" + tok[i:i + 2], NUMBER_PIECE_WEIGHT) for i in range(0, len(tok), 2)]
        elif tok in MEANING:
            out.append((MEANING[tok], 1.0))
    return out


class VectorIndex:
    def __init__(self, docs: List[dict]):
        self.docs = docs
        toks = [embed_tokens(d["text"]) for d in docs]
        df = Counter(t for ts in toks for t in {t for t, _ in ts})
        self.idf = {t: math.log(len(docs) / n) + 1 for t, n in df.items()}
        self.vecs = [self.embed(d["text"]) for d in docs]

    def embed(self, text: str) -> Dict[str, float]:
        vec: Dict[str, float] = Counter()
        for t, w in embed_tokens(text):
            if t in self.idf:
                vec[t] += w * self.idf[t]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[str, float]]:
        q = self.embed(query)
        scored = [(d["name"], sum(v * q.get(t, 0.0) for t, v in vec.items()))
                  for d, vec in zip(self.docs, self.vecs)]
        return sorted([s for s in scored if s[1] > 0], key=lambda s: -s[1])[:k]


# =============================================================================
# 2. Keyword search: BM25, with a tokenizer that keeps IDs whole
# =============================================================================
STOP = set("a an the and or of to is are be it i my me you your we can do does how what was has "
           "been for with in on at by this that so if as not but will right when".split())
ID_TOKEN = re.compile(r"[a-z]+-\d+|#?\d+|[a-z]+")


def keyword_tokens(text: str) -> List[str]:
    """'#4822' stays '4822' and 'ERR-4012' stays 'err-4012': one token each."""
    return [t.lstrip("#") for t in ID_TOKEN.findall(text.lower()) if t not in STOP]


class BM25Index:
    def __init__(self, docs: List[dict], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.toks = [keyword_tokens(d["text"]) for d in docs]
        self.avg = sum(map(len, self.toks)) / len(docs)
        df = Counter(t for ts in self.toks for t in set(ts))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[str, float]]:
        q = keyword_tokens(query)
        scored = []
        for d, toks in zip(self.docs, self.toks):
            tf = Counter(toks)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * len(toks) / self.avg))
                    for t in q if t in tf)
            if s > 0:
                scored.append((d["name"], s))
        return sorted(scored, key=lambda s: -s[1])[:k]


# =============================================================================
# 3. Hybrid search: reciprocal rank fusion
# =============================================================================
def rrf(*ranked_lists: List[Tuple[str, float]], k: int = RRF_K) -> List[Tuple[str, float]]:
    """Each document scores 1 / (60 + rank) in each list, and the scores are added."""
    score: Dict[str, float] = Counter()
    for ranked in ranked_lists:
        for rank, (name, _) in enumerate(ranked, start=1):
            score[name] += 1.0 / (k + rank)
    return sorted(score.items(), key=lambda s: -s[1])


# =============================================================================
# 4. The ID step: find IDs in the question, filter exactly, or say "not found"
# =============================================================================
ID_PATTERN = re.compile(r"#(\d{3,})|\b([A-Z]{2,5}-\d{3,})\b", re.I)


def find_ids(text: str) -> List[str]:
    return [(a or b).lower() for a, b in ID_PATTERN.findall(text)]


def one_digit_away(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


class Searcher:
    def __init__(self, docs: List[dict]):
        self.docs = docs
        self.vector = VectorIndex(docs)
        self.keyword = BM25Index(docs)

    def vector_only(self, q: str) -> str:
        top = self.vector.search(q)
        return top[0][0] if top else NOT_FOUND

    def keyword_only(self, q: str) -> str:
        top = self.keyword.search(q)
        return top[0][0] if top else NOT_FOUND

    def hybrid(self, q: str) -> str:
        top = rrf(self.vector.search(q), self.keyword.search(q))
        return top[0][0] if top else NOT_FOUND

    def hybrid_with_id_filter(self, q: str) -> str:
        ids = find_ids(q)
        if not ids:                                     # no ID: plain hybrid search
            return self.hybrid(q)
        allowed = {d["name"] for d in self.docs if set(ids) & set(d["ids"])}
        if not allowed:                                 # never answer from a near miss
            return NOT_FOUND
        merged = rrf(self.vector.search(q, k=len(self.docs)), self.keyword.search(q, k=len(self.docs)))
        return next(name for name, _ in merged if name in allowed)

    def not_found_message(self, q: str) -> str:
        wanted = find_ids(q)
        close = sorted({i for d in self.docs for i in d["ids"] for w in wanted if one_digit_away(i, w)})
        msg = f"I couldn't find {', '.join('#' + w for w in wanted)}. Please check the number."
        return msg + (f" Did you mean {' or '.join('#' + c for c in close)}?" if close else "")


# =============================================================================
# 5. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


METHODS = [("Vector only", "vector_only"),
           ("Keyword only (BM25)", "keyword_only"),
           ("Hybrid (RRF)", "hybrid"),
           ("Hybrid + ID filter", "hybrid_with_id_filter")]


def evaluate(searcher: Searcher, questions, method: str) -> List[dict]:
    rows = []
    for q, want, kind in questions:
        got = getattr(searcher, method)(q)
        rows.append({"question": q, "want": want, "got": got, "kind": kind, "ok": got == want})
    return rows


def accuracy(rows: List[dict], kind: str = "") -> float:
    rows = [r for r in rows if not kind or r["kind"] == kind]
    return sum(r["ok"] for r in rows) / len(rows)


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    docs = load_docs(DATA_DIR / "notes")
    questions = load_questions(DATA_DIR / "questions.json")
    searcher = Searcher(docs)
    n_id = sum(k == ID for _, _, k in questions)
    say(f"Knowledge base: {len(docs)} support notes. Questions: {n_id} with an ID, "
        f"{len(questions) - n_id} without.")
    say(f"Tokenizer check: {keyword_tokens('Order #4822 failed with ERR-4012')}")

    results = {name: evaluate(searcher, questions, m) for name, m in METHODS}
    for name, _ in METHODS:
        rows = results[name]
        say()
        say(f"=== {name} ===")
        for r in rows:
            mark = "OK  " if r["ok"] else "MISS"
            say(f"  {mark} {r['question']:<58} -> {r['got']:<15} wanted {r['want']}")
        say(f"  ID questions: {accuracy(rows, ID):.0%}   Normal questions: {accuracy(rows, OPEN):.0%}")

    say()
    say("=== Not found: the answer the user sees ===")
    q = "Where is my order #4899?"
    say(f"  {q}  ->  {searcher.not_found_message(q)}")
    q = "Where is order #4288?"
    say(f"  {q}  ->  {searcher.not_found_message(q)}")

    say()
    say("=== Report: accuracy for each method ===")
    say(f"{'':<18}" + "".join(f"{n:>22}" for n, _ in METHODS))
    for label, kind in (("ID questions", ID), ("Normal questions", OPEN), ("All questions", "")):
        say(f"{label:<18}" + "".join(f"{accuracy(results[n], kind):>22.0%}" for n, _ in METHODS))

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "hybrid_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    metrics = {n: {"id_questions": accuracy(results[n], ID), "normal_questions": accuracy(results[n], OPEN),
                   "rows": results[n]} for n, _ in METHODS}
    (OUTPUT_DIR / "hybrid_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'hybrid_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
