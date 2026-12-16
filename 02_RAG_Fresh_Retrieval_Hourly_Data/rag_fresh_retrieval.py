"""
DotNet Office - AI Interview Masterclass - Episode 2
Why Your RAG Gives Stale Answers When Data Changes Every Hour | Keeping Retrieval Fresh

Staleness hides in five layers: ingestion, the index, deletes, the cache, ranking.
This file fixes each one and compares it with a naive pipeline:
  - change feed with a watermark + content hash   (process only what changed)
  - upsert by document version                    (write new -> flip pointer -> delete old)
  - tombstones                                    (deletes are events too)
  - cache key with document versions              (old answers stop matching)
  - freshness lag                                 (source change -> searchable)

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_fresh_retrieval.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/freshness_report.txt   the full log you see in the console
        output/fresh_index.json       the final index: current version of every document

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
FRESHNESS_TARGET_SEC = 5 * 60          # target: a price change is searchable within 5 minutes
INDEXER_EVERY_SEC = 2 * 60             # our incremental indexer runs every 2 minutes


# =============================================================================
# 0. Sample dataset: a demo shop's pages at 9 AM, and the change log for sale day
# =============================================================================
_CATALOG = [
    {"doc_id": "earbuds", "updated_at": "09:00:00",
     "text": "# Wireless earbuds\nPrice of the wireless earbuds: Rs 1,999.\nUp to 30 hours of battery with the case."},
    {"doc_id": "return_policy", "updated_at": "09:00:00",
     "text": "# Return policy\nReturn window: 10 days from delivery.\nRefunds reach your account in 5 to 7 business days."},
    {"doc_id": "festive10_offer", "updated_at": "09:00:00",
     "text": "# FESTIVE10 offer\nUse code FESTIVE10 to get 10% off. The FESTIVE10 offer is valid today."},
    {"doc_id": "smartwatch", "updated_at": "09:00:00",
     "text": "# Smartwatch\nPrice of the smartwatch: Rs 3,499.\nWater resistant up to 50 metres."},
    {"doc_id": "power_bank", "updated_at": "09:00:00",
     "text": "# Power bank\nPrice of the 20000 mAh power bank: Rs 1,299.\nCharges two phones at once."},
    {"doc_id": "laptop_bag", "updated_at": "09:00:00",
     "text": "# Laptop bag\nPrice of the laptop bag: Rs 899.\nFits laptops up to 15.6 inches."},
]
_CHANGES = [  # what the source system changed during the day
    {"at": "10:00:40", "op": "upsert", "doc_id": "earbuds",
     "text": "# Wireless earbuds\nSale price of the wireless earbuds: Rs 1,499.\nUp to 30 hours of battery with the case."},
    {"at": "10:15:00", "op": "upsert", "doc_id": "smartwatch",      # touched, same text
     "text": _CATALOG[3]["text"]},
    {"at": "10:30:20", "op": "upsert", "doc_id": "return_policy",
     "text": "# Return policy\nReturn window for sale orders: 7 days from delivery.\nRefunds reach your account in 5 to 7 business days."},
    {"at": "10:45:00", "op": "upsert", "doc_id": "power_bank",      # touched, same text
     "text": _CATALOG[4]["text"]},
    {"at": "11:00:10", "op": "delete", "doc_id": "festive10_offer"},  # offer expired, page removed
]
QUESTIONS = [
    "What is the price of the wireless earbuds?",
    "What is the return window?",
    "Is the FESTIVE10 offer valid?",
]


def ensure_sample_data() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name, rows in (("catalog_0900.json", _CATALOG), ("changes.json", _CHANGES)):
        path = DATA_DIR / name
        if not path.exists():
            path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_json(name: str) -> list:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def secs(hhmmss: str) -> int:
    h, m, s = (int(x) for x in hhmmss.split(":"))
    return h * 3600 + m * 60 + s


def clock(t: int) -> str:
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# =============================================================================
# 1. The index: chunks carry doc_id + version; a pointer table says which is current
# =============================================================================
def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def to_chunks(text: str) -> List[str]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = lines[0].lstrip("# ") if lines else ""
    return [f"{title}: {l}" for l in lines[1:]]


class Index:
    def __init__(self) -> None:
        self.chunks: Dict[Tuple[str, int], List[str]] = {}   # (doc_id, version) -> chunks
        self.current: Dict[str, int] = {}                    # doc_id -> current version

    def search(self, query: str) -> Optional[Tuple[str, int, str]]:
        """BM25 over current versions only. Returns (doc_id, version, chunk)."""
        docs = [(d, v, c) for (d, v), cs in self.chunks.items()
                if self.current.get(d) == v for c in cs]
        if not docs:
            return None
        toks = [tokenize(c) for _, _, c in docs]
        avg = sum(map(len, toks)) / len(toks)
        df = Counter(t for ts in toks for t in set(ts))
        best, best_score = None, 0.0
        for (d, v, c), ts in zip(docs, toks):
            tf = Counter(ts)
            score = 0.0
            for q in set(tokenize(query)):
                if q in tf:
                    idf = math.log(1 + (len(docs) - df[q] + 0.5) / (df[q] + 0.5))
                    score += idf * tf[q] * 2.2 / (tf[q] + 1.2 * (0.25 + 0.75 * len(ts) / avg))
            if score > best_score:
                best, best_score = (d, v, c), score
        return best if best_score >= 2.0 else None


# =============================================================================
# 2. Upsert and delete: never a moment with zero copies or two copies of a page
# =============================================================================
def upsert_document(index: Index, doc_id: str, text: str) -> int:
    old = index.current.get(doc_id)
    new = (old or 0) + 1
    index.chunks[(doc_id, new)] = to_chunks(text)   # 1. write new chunks (queries still read old)
    index.current[doc_id] = new                     # 2. flip the pointer in one step
    if old is not None:
        index.chunks.pop((doc_id, old), None)       # 3. delete the old chunks
    return new


def delete_document(index: Index, doc_id: str) -> int:
    """Tombstone: remove the pointer and every chunk with this doc_id."""
    index.current.pop(doc_id, None)
    keys = [k for k in index.chunks if k[0] == doc_id]
    for k in keys:
        del index.chunks[k]
    return len(keys)


# =============================================================================
# 3. Change feed: watermark + content hash, so we process only what changed
# =============================================================================
class FreshIndexer:
    def __init__(self, index: Index) -> None:
        self.index = index
        self.watermark = 0
        self.hashes: Dict[str, str] = {}
        self.reindexed: List[str] = []
        self.skipped: List[str] = []
        self.tombstones: Dict[str, int] = {}
        self.lags: List[Tuple[str, int]] = []          # (doc_id, seconds from change to searchable)

    def load(self, catalog: list) -> None:
        for row in catalog:
            upsert_document(self.index, row["doc_id"], row["text"])
            self.hashes[row["doc_id"]] = text_hash(row["text"])
        self.watermark = max(secs(r["updated_at"]) for r in catalog)

    def run(self, changes: list, now: int) -> None:
        new = sorted((c for c in changes if self.watermark < secs(c["at"]) <= now),
                     key=lambda c: secs(c["at"]))
        for c in new:
            doc_id = c["doc_id"]
            self.watermark = secs(c["at"])               # remember: processed up to here
            if c["op"] == "delete":
                delete_document(self.index, doc_id)
                self.hashes.pop(doc_id, None)
                self.tombstones[doc_id] = secs(c["at"])
                self.reindexed.append(doc_id)
            elif text_hash(c["text"]) == self.hashes.get(doc_id):
                self.skipped.append(doc_id)              # touched, but same content: skip
                continue
            else:
                upsert_document(self.index, doc_id, c["text"])
                self.hashes[doc_id] = text_hash(c["text"])
                self.reindexed.append(doc_id)
            self.lags.append((doc_id, now - secs(c["at"])))


# =============================================================================
# 4. Cache: the key holds the question AND the versions of the documents used
# =============================================================================
class VersionedCache:
    def __init__(self, index: Index) -> None:
        self.index = index
        self.store: Dict[Tuple[str, str, int], str] = {}

    def get(self, question: str) -> Optional[str]:
        for (q, doc_id, version), answer in self.store.items():
            if q == question.lower() and self.index.current.get(doc_id) == version:
                return answer
        return None                                     # version changed -> old answer no longer matches

    def put(self, question: str, doc_id: str, version: int, answer: str) -> None:
        self.store[(question.lower(), doc_id, version)] = answer


def answer_from(hit: Optional[Tuple[str, int, str]], question: str,
                tombstones: Dict[str, int]) -> str:
    """Stand-in for the LLM: answers only from the retrieved chunk."""
    if hit is None:
        for doc_id in tombstones:
            if set(tokenize(doc_id.replace("_", " "))) & set(tokenize(question)):
                return f"{doc_id.split('_')[0].upper()} has ended. It was removed at {clock(tombstones[doc_id])}."
        return "I don't have current information on that."
    return hit[2]


class FreshPipeline:
    def __init__(self) -> None:
        self.index = Index()
        self.indexer = FreshIndexer(self.index)
        self.cache = VersionedCache(self.index)

    def ask(self, question: str) -> str:
        cached = self.cache.get(question)
        if cached:
            return cached
        hit = self.index.search(question)
        answer = answer_from(hit, question, self.indexer.tombstones)
        if hit:
            self.cache.put(question, hit[0], hit[1], answer)
        return answer


# =============================================================================
# 5. For comparison: a naive pipeline (append only, ignore deletes, cache by text)
# =============================================================================
class NaivePipeline:
    def __init__(self) -> None:
        self.chunks: List[Tuple[str, str]] = []           # (doc_id, chunk), appended forever
        self.cache: Dict[str, Tuple[str, int]] = {}       # question -> (answer, created_at)
        self.ttl = 24 * 3600

    def load(self, catalog: list) -> None:
        for row in catalog:
            self.chunks += [(row["doc_id"], c) for c in to_chunks(row["text"])]

    def run(self, changes: list, since: int, now: int) -> None:
        for c in changes:
            if since < secs(c["at"]) <= now and c["op"] == "upsert":   # deletes are ignored
                self.chunks += [(c["doc_id"], ch) for ch in to_chunks(c["text"])]

    def ask(self, question: str, now: int) -> str:
        hit = self.cache.get(question.lower())
        if hit and now - hit[1] < self.ttl:
            return hit[0]
        index = Index()                                   # old and new copies are all searchable
        for i, (doc_id, ch) in enumerate(self.chunks):
            index.chunks[(f"{doc_id}#{i}", 0)] = [ch]
            index.current[f"{doc_id}#{i}"] = 0
        r = index.search(question)
        answer = r[2] if r else "I don't have current information on that."
        self.cache[question.lower()] = (answer, now)
        return answer


# =============================================================================
# 6. Sale day: run both pipelines, ask the same questions at 11:10
# =============================================================================
def main() -> str:
    ensure_sample_data()
    catalog, changes = load_json("catalog_0900.json"), load_json("changes.json")
    log: List[str] = []
    say = lambda s="": (print(s), log.append(s))

    fresh, naive = FreshPipeline(), NaivePipeline()
    fresh.indexer.load(catalog)
    naive.load(catalog)

    say("=== 09:00  Customers ask about the earbuds price (both pipelines cache the answer) ===")
    say(f"Naive: {naive.ask(QUESTIONS[0], secs('09:00:00'))}")
    say(f"Fresh: {fresh.ask(QUESTIONS[0])}")

    say("\n=== 09:00 to 11:10  Source changes, indexer runs every 2 minutes ===")
    for c in changes:
        say(f"  {c['at']}  {c['op']:<6} {c['doc_id']}")
    t, last = secs("09:00:00"), secs("09:00:00")
    while t < secs("11:10:00"):
        t += INDEXER_EVERY_SEC
        fresh.indexer.run(changes, t)
        naive.run(changes, last, t)
        last = t

    now = secs("11:10:00")
    say("\n=== 11:10  Same three questions to both pipelines ===")
    for q in QUESTIONS:
        say(f"Q: {q}")
        say(f"   Naive: {naive.ask(q, now)}")
        say(f"   Fresh: {fresh.ask(q)}")

    ix = fresh.indexer
    worst_doc, worst = max(ix.lags, key=lambda x: x[1])
    say("\n=== Freshness report ===")
    for doc_id, lag in ix.lags:
        say(f"  {doc_id:<16} searchable after {lag // 60}m {lag % 60:02d}s")
    ok = "inside" if worst <= FRESHNESS_TARGET_SEC else "MISSED"
    say(f"Worst freshness lag: {worst // 60}m {worst % 60:02d}s ({worst_doc}), {ok} the 5 minute target")
    say(f"Re-indexed {len(ix.reindexed)} of {len(catalog)} documents: {', '.join(ix.reindexed)}")
    say(f"Skipped by the hash check (same content): {', '.join(ix.skipped)}")
    say(f"Naive index holds {len(naive.chunks)} chunks; fresh index holds "
        f"{sum(len(c) for c in fresh.index.chunks.values())}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "freshness_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    state = {d: {"version": v, "chunks": fresh.index.chunks[(d, v)]}
             for d, v in sorted(fresh.index.current.items())}
    (OUTPUT_DIR / "fresh_index.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    say(f"\nSaved: {OUTPUT_DIR / 'freshness_report.txt'}")
    return "\n".join(log)


if __name__ == "__main__":
    main()
