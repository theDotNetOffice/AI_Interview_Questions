"""
DotNet Office - AI Interview Masterclass - Episode 5
Why RAG Quality Drops After 3 Months With No Code Change | Detecting and Fixing Drift

No code change doesn't mean no change. The documents, the questions, the embedding
model and the index all drift. This file shows how to catch it and fix it:
  - a golden question set, run like a nightly job, with recall@5
  - the average top score, and the questions with the lowest scores
  - counts of duplicate titles (old versions still active) and almost empty chunks
  - fixes: retire old versions, drop almost empty chunks, add keyword search
    next to vector search (hybrid search), so new words still match

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_drift_monitor.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/drift_report.txt     the full log you see in the console
        output/drift_metrics.json   every number, before and after the fixes

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
TOP_K = 5
RECALL_ALERT_DROP = 0.05               # alert when recall drops more than 5 points
NEAR_EMPTY_WORDS = 6                   # a chunk with fewer words than this is "almost empty"


# =============================================================================
# 0. Sample dataset: a demo fashion store's help pages in March and in June
# =============================================================================
def _page(page, version, title, text):
    return {"page": page, "version": version, "title": title, "text": text}


_MARCH = [
    _page("returns", 1, "Return policy",
          "You can return clothes, shoes and accessories within 30 days of delivery. Items must be unworn, "
          "with tags attached. Start a return from My Orders and a courier picks it up from your address."),
    _page("exchanges", 1, "Exchanges",
          "You can exchange an item for another size or colour within 30 days of delivery. The new item is sent "
          "when the courier picks up the old one, so you pay nothing extra."),
    _page("refunds", 1, "Refund time",
          "Refunds go back to your original payment method within 5 to 7 working days after the returned item "
          "reaches our warehouse. Cash on delivery orders are refunded to your bank account."),
    _page("delivery", 1, "Delivery times",
          "Standard delivery takes 3 to 5 working days in most cities and up to 8 working days in remote areas. "
          "Delivery is free on orders above Rs 799."),
    _page("payments", 1, "Payment methods",
          "We accept credit cards, debit cards, UPI, net banking and cash on delivery. Cash on delivery is "
          "available on orders up to Rs 10,000."),
    _page("cancellations", 1, "Cancelling an order",
          "You can cancel an order from My Orders until it is shipped. After shipping, refuse the delivery "
          "or start a return once it arrives."),
    _page("size-guide", 1, "Size guide",
          "Measure your chest, waist and hips and compare them with the size chart on each product page. "
          "If you are between two sizes, choose the larger size for a relaxed fit."),
    _page("gift-cards", 1, "Gift cards",
          "Gift cards can be used for any product and are valid for one year. Enter the gift card code at "
          "checkout. The remaining balance stays on the card."),
    _page("damaged", 1, "Damaged or wrong item",
          "If you receive a damaged or wrong item, report it within 48 hours from My Orders with a photo. "
          "We send a replacement or a full refund."),
    _page("loyalty", 1, "Loyalty points",
          "Earn one loyalty point for every Rs 100 you spend. Points can be used as a discount on your next "
          "order and expire after twelve months."),
    _page("tracking", 1, "Track your order",
          "Open My Orders to see where your parcel is. The tracking link is also sent by SMS once the order "
          "leaves the warehouse."),
    _page("address", 1, "Change delivery address",
          "You can change the delivery address from My Orders until the order is packed. After that the "
          "address cannot be changed."),
    _page("invoice", 1, "Download an invoice",
          "Every order has a GST invoice. Download it from My Orders under the order details."),
    _page("coupons", 1, "Coupons and offers",
          "Apply one coupon per order at checkout. Coupons cannot be combined and do not apply to gift cards."),
    _page("store-pickup", 1, "Store pickup",
          "Choose store pickup at checkout to collect your order from a partner store near you, free of charge."),
    _page("account", 1, "Your account",
          "Sign in with your mobile number and a one-time code. Update your name, email and saved addresses "
          "under My Account."),
    _page("care", 1, "Fabric care",
          "Wash cotton in cold water and dry it in the shade. Silk and wool should be dry cleaned."),
    _page("international", 1, "International orders",
          "We ship only within India for now. International cards are accepted for orders delivered in India."),
    _page("wishlist", 1, "Wishlist",
          "Tap the heart on any product to save it to your wishlist. We tell you when a saved item goes on sale."),
    _page("cod", 1, "Cash on delivery",
          "Cash on delivery is available for orders up to Rs 10,000 in most pin codes. Keep exact change ready."),
]

_JUNE = list(_MARCH) + [
    # Old versions are never removed, so each policy now exists more than once
    _page("returns", 2, "Return policy",
          "Return window update: most items can be sent back within 15 days of delivery. Tags must still be "
          "attached. Use My Orders to book a pickup."),
    _page("exchanges", 2, "Exchanges",
          "Exchange window update: size or colour exchanges are accepted within 15 days of delivery, with a "
          "pickup booked from My Orders."),
    _page("returns", 3, "Return policy",
          "Returns from June: send back unused items in 15 days. Sale items have their own rules."),
    _page("delivery", 3, "Delivery times",
          "From June, orders reach most metro cities in 2 working days, other places in up to 6."),
    _page("refunds", 2, "Refund time",
          "Refund update: money for returned items is credited to the original payment mode within 3 to 5 "
          "working days once quality check is done."),
    _page("delivery", 2, "Delivery times",
          "Delivery update: standard orders arrive in 2 to 4 working days in metro cities and up to 7 in remote "
          "areas. Free above Rs 999."),
    # New pages about things that didn't exist in March
    _page("big-fashion-days", 1, "Big Fashion Days sale",
          "Big Fashion Days (BFD) runs from 12 to 16 June. BFD discounts apply on the sale price. BFD stuff "
          "is exchangeable but not returnable."),
    _page("flashpass", 1, "FlashPass delivery",
          "FlashPass is our new same-day delivery membership. The FlashPass price is Rs 199 a month, with free "
          "same-day delivery in eight metro cities, including Pune."),
    _page("urbanloom", 1, "Urbanloom brand",
          "Urbanloom is a new handloom brand on our store. Every Urbanloom kurta and saree is made to order, "
          "so Urbanloom items cannot be returned or exchanged."),
    # A new PDF template broke parsing: these chunks are only headers and page numbers
]
_JUNE += [_page("lookbook-pdf-%d" % n, 1, "Summer lookbook (PDF) page %d" % n,
                "%s | Page %d of 16" % (("Return days", "Exchange size", "Refund time", "Delivery days")[(n - 1) // 4], n))
          for n in range(1, 17)]

GOLDEN = [  # written at launch in March: question -> the page that should be found
    ("How many days do I have to return a dress?", "returns"),
    ("Can I exchange shoes for a different size?", "exchanges"),
    ("When will I get my refund after returning an item?", "refunds"),
    ("How long does standard delivery take?", "delivery"),
    ("Do you accept UPI and cash on delivery?", "payments"),
    ("How do I cancel my order before it ships?", "cancellations"),
    ("Which size should I choose if I am between two sizes?", "size-guide"),
    ("How long is a gift card valid?", "gift-cards"),
    ("I received a damaged item, what should I do?", "damaged"),
    ("How do I earn and use loyalty points?", "loyalty"),
]

JUNE_QUESTIONS = [  # real user questions from June, read after the monitor flagged them
    ("BFD kab tak hai?", "big-fashion-days"),
    ("Is BFD stuff exchangeable?", "big-fashion-days"),
    ("FlashPass ka price kya hai?", "flashpass"),
    ("Is FlashPass in Pune?", "flashpass"),
    ("Urbanloom kurta wapas ho sakta hai?", "urbanloom"),
]


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the two knowledge bases and the question sets, if they aren't there yet."""
    if folder.exists():
        return
    for month, docs in (("march", _MARCH), ("june", _JUNE)):
        (folder / month).mkdir(parents=True)
        for i, d in enumerate(docs, 1):
            head = f"title: {d['title']}\npage: {d['page']}\nversion: {d['version']}\n---\n"
            (folder / month / f"{i:02d}_{d['page']}_v{d['version']}.md").write_text(head + d["text"] + "\n", encoding="utf-8")
    (folder / "golden_questions.json").write_text(json.dumps(GOLDEN, indent=2), encoding="utf-8")
    (folder / "june_questions.json").write_text(json.dumps(JUNE_QUESTIONS, indent=2), encoding="utf-8")


def load_docs(folder: Path) -> List[dict]:
    docs = []
    for p in sorted(folder.glob("*.md")):
        head, text = p.read_text(encoding="utf-8").split("---\n", 1)
        meta = dict(line.split(": ", 1) for line in head.strip().splitlines())
        docs.append({"id": p.stem, "page": meta["page"], "version": int(meta["version"]),
                     "title": meta["title"], "text": text.strip()})
    return docs


# =============================================================================
# 1. A stand-in embedding model whose vocabulary was frozen in March
# =============================================================================
STOP = set("a an the and or of to in on for is are be it i my me you your we our can do does how what when "
           "which with from at by this that so if as not but up after before have has will get".split())


def words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class FrozenVocabEmbedder:
    """Like a real model that has never seen your new product names: unknown words add nothing."""

    def __init__(self, training_texts: List[str]):
        known = sorted({w for t in training_texts for w in words(t)})
        self.vocab = {w: i for i, w in enumerate(known)}

    def embed(self, text: str) -> Dict[int, float]:
        counts = Counter(self.vocab[w] for w in words(text) if w in self.vocab)
        norm = math.sqrt(sum(c * c for c in counts.values())) or 1.0
        return {i: c / norm for i, c in counts.items()}


def cosine(a: Dict[int, float], b: Dict[int, float]) -> float:
    return sum(v * b.get(i, 0.0) for i, v in a.items())


# =============================================================================
# 2. Vector search and the golden-set evaluation (recall@5)
# =============================================================================
class VectorIndex:
    def __init__(self, model: FrozenVocabEmbedder, docs: List[dict]):
        self.model, self.docs = model, docs
        self.vectors = [model.embed(d["title"] + " " + d["text"]) for d in docs]

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[dict, float]]:
        q = self.model.embed(query)
        scored = [(d, cosine(q, v)) for d, v in zip(self.docs, self.vectors)]
        return sorted(scored, key=lambda x: -x[1])[:k]


def correct_ids(docs: List[dict], page: str) -> set:
    """The right answer is the latest version of the expected page."""
    latest = max(d["version"] for d in docs if d["page"] == page)
    return {d["id"] for d in docs if d["page"] == page and d["version"] == latest}


def recall_at_k(search, docs: List[dict], questions, k: int = TOP_K) -> float:
    hits = 0
    for q, page in questions:
        found = {d["id"] for d, _ in search(q, k)}
        if correct_ids(docs, page) & found:            # the right page is in the top k
            hits += 1
    return hits / len(questions)


# =============================================================================
# 3. The drift monitor
# =============================================================================
@dataclass
class Health:
    recall: float
    avg_top_score: float
    low_score_questions: List[Tuple[str, float]]
    duplicate_titles: int
    near_empty_chunks: int


def monitor(search, docs: List[dict], questions) -> Health:
    tops = []
    for q, _ in questions:
        best = search(q, 1)
        tops.append((q, best[0][1] if best else 0.0))
    titles = Counter(d["title"] for d in docs)
    return Health(
        recall=recall_at_k(search, docs, questions),
        avg_top_score=sum(s for _, s in tops) / len(tops),
        low_score_questions=sorted(tops, key=lambda x: x[1])[:5],
        duplicate_titles=sum(n - 1 for n in titles.values() if n > 1),
        near_empty_chunks=sum(1 for d in docs if len(words(d["text"])) < NEAR_EMPTY_WORDS),
    )


def warnings(now: Health, baseline: Health) -> List[str]:
    out = []
    if baseline.recall - now.recall > RECALL_ALERT_DROP:
        out.append(f"ALERT recall@{TOP_K} dropped from {baseline.recall:.0%} to {now.recall:.0%}")
    if now.duplicate_titles:
        out.append(f"WARN {now.duplicate_titles} documents share a title with another one (old versions still active)")
    if now.near_empty_chunks:
        out.append(f"WARN {now.near_empty_chunks} chunks are almost empty (check parsing)")
    return out


# =============================================================================
# 4. The fixes
# =============================================================================
def retire_old_versions(docs: List[dict]) -> List[dict]:
    latest = {}
    for d in docs:
        latest[d["page"]] = max(latest.get(d["page"], 0), d["version"])
    return [d for d in docs if d["version"] == latest[d["page"]]]


def drop_near_empty(docs: List[dict]) -> List[dict]:
    return [d for d in docs if len(words(d["text"])) >= NEAR_EMPTY_WORDS]


class KeywordIndex:
    """Plain BM25 over today's documents: it knows every word, including new product names."""

    def __init__(self, docs: List[dict], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tokens = [words(d["title"] + " " + d["text"]) for d in docs]
        self.avg = sum(map(len, self.tokens)) / len(self.tokens)
        df = Counter(w for t in self.tokens for w in set(t))
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[dict, float]]:
        q = words(query)
        scores = []
        for d, t in zip(self.docs, self.tokens):
            tf = Counter(t)
            s = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) /
                    (tf[w] + self.k1 * (1 - self.b + self.b * len(t) / self.avg)) for w in q if w in tf)
            scores.append((d, s))
        return sorted(scores, key=lambda x: -x[1])[:k]


def hybrid_search(vector: VectorIndex, keyword: KeywordIndex):
    """Reciprocal rank fusion: a page found by either search moves up."""
    def search(query: str, k: int = TOP_K) -> List[Tuple[dict, float]]:
        fused: Dict[str, float] = {}
        docs: Dict[str, dict] = {}
        n = len(vector.docs)
        for results in (vector.search(query, n), keyword.search(query, n)):
            for rank, (d, score) in enumerate(results):
                if score > 0:
                    fused[d["id"]] = fused.get(d["id"], 0.0) + 1 / (60 + rank)
                    docs[d["id"]] = d
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(docs[i], fused[i]) for i in top]
    return search


# =============================================================================
# 5. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


def show(say, label: str, h: Health, base: Health = None) -> None:
    say(f"{label}: recall@{TOP_K} {h.recall:.0%}   duplicate titles {h.duplicate_titles}   "
        f"almost empty chunks {h.near_empty_chunks}")
    for w in (warnings(h, base) if base else []):
        say("  " + w)


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    march, june = load_docs(DATA_DIR / "march"), load_docs(DATA_DIR / "june")
    golden = [tuple(x) for x in json.loads((DATA_DIR / "golden_questions.json").read_text(encoding="utf-8"))]
    june_q = [tuple(x) for x in json.loads((DATA_DIR / "june_questions.json").read_text(encoding="utf-8"))]
    model = FrozenVocabEmbedder([d["title"] + " " + d["text"] for d in march])   # frozen in March
    all_q = golden + june_q
    metrics = {}

    say("=== March: launch day ===")
    march_health = monitor(VectorIndex(model, march).search, march, golden)
    show(say, "Golden set", march_health)
    say("  No warnings.")
    metrics["march"] = march_health.__dict__

    say()
    say("=== June: same code, same model, three months of new data ===")
    v_june = VectorIndex(model, june)
    june_golden = monitor(v_june.search, june, golden)
    show(say, "Golden set", june_golden, march_health)
    june_all = monitor(v_june.search, june, all_q)
    say(f"Average top score: {june_all.avg_top_score:.2f} (March: {march_health.avg_top_score:.2f})")
    say("Lowest-score questions this week (read them!):")
    for q, s in june_all.low_score_questions:
        say(f"  {s:.2f}  {q}")
    say(f"New June questions: recall@{TOP_K} {recall_at_k(v_june.search, june, june_q):.0%}")
    metrics["june"] = dict(june_golden.__dict__, avg_top_score=june_all.avg_top_score,
                           low_score_questions=june_all.low_score_questions,
                           june_questions_recall=recall_at_k(v_june.search, june, june_q))

    say()
    say("=== Fixes: retire old versions, drop almost empty chunks, add keyword search ===")
    cleaned = drop_near_empty(retire_old_versions(june))
    say(f"Documents: {len(june)} -> {len(cleaned)} "
        f"(retired {len(june) - len(retire_old_versions(june))} old versions, "
        f"dropped {len(retire_old_versions(june)) - len(cleaned)} almost empty chunks)")
    fixed = hybrid_search(VectorIndex(model, cleaned), KeywordIndex(cleaned))
    fixed_golden = monitor(fixed, cleaned, golden)
    show(say, "Golden set", fixed_golden, march_health)
    say(f"New June questions: recall@{TOP_K} {recall_at_k(fixed, cleaned, june_q):.0%}")
    for q, page in june_q[::2]:
        say(f"  {q:<55} -> {fixed(q, 1)[0][0]['page']}")
    metrics["fixed"] = dict(fixed_golden.__dict__, june_questions_recall=recall_at_k(fixed, cleaned, june_q))

    say()
    say("=== Report: before and after ===")
    say(f"{'':<34}{'March':>8}{'June':>8}{'Fixed':>8}")
    say(f"{'Golden set recall@5':<34}{march_health.recall:>8.0%}{june_golden.recall:>8.0%}{fixed_golden.recall:>8.0%}")
    say(f"{'New June questions recall@5':<34}{'-':>8}{metrics['june']['june_questions_recall']:>8.0%}"
        f"{metrics['fixed']['june_questions_recall']:>8.0%}")
    say(f"{'Duplicate titles':<34}{march_health.duplicate_titles:>8}{june_golden.duplicate_titles:>8}{fixed_golden.duplicate_titles:>8}")
    say(f"{'Almost empty chunks':<34}{march_health.near_empty_chunks:>8}{june_golden.near_empty_chunks:>8}{fixed_golden.near_empty_chunks:>8}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "drift_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "drift_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'drift_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
