"""
DotNet Office - AI Interview Masterclass - Episode 3
Why RAG Caches Serve Outdated Answers | Cache Invalidation When Documents Change

A RAG answer is built from several documents, but a plain cache only knows the question.
So when a document changes, nobody knows which answers to delete. This file fixes that:
  - every cached answer stores its sources with versions   (fd-rates v4)
  - a dependency index: doc_id -> cache entries            (invalidate exactly those)
  - validate on read                                       (lost or late events are caught)
  - safe put                                               (a slow request can't write an old answer back)
  - cache key scoped by audience                           (no personal answers in a shared cache)
and compares it with a naive semantic cache that only has a 24 hour expiry.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_cache_invalidation.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/cache_report.txt    the full log you see in the console
        output/cache_state.json    what is left in the cache, with sources and versions

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
NAIVE_TTL_SEC = 24 * 3600              # the naive cache trusts an answer for 24 hours
MATCH_THRESHOLD = 0.6                  # how similar two questions must be to share a cache entry


# =============================================================================
# 0. Sample dataset: three pages from a demo bank, and one change at 10:00
# =============================================================================
_PAGES = [
    {"doc_id": "fd-rates", "version": 4,
     "text": "# Fixed deposit rates\nOne-year fixed deposit rate: 7.10% per year.\n"
             "Two-year fixed deposit rate: 7.25% per year."},
    {"doc_id": "savings-charges", "version": 2,
     "text": "# Savings account charges\nSavings account charges: no fee if the monthly average balance is Rs 10,000.\n"
             "Below that, the charge is Rs 250 per quarter."},
    {"doc_id": "home-loans", "version": 3,
     "text": "# Home loans\nHome loan interest rate: 8.50% per year, floating.\n"
             "Processing fee: 0.5% of the loan amount."},
]
_CHANGES = [  # the bank revises the one-year FD rate at 10:00
    {"at": "10:00:00", "doc_id": "fd-rates", "version": 5,
     "text": "# Fixed deposit rates\nOne-year fixed deposit rate: 6.90% per year.\n"
             "Two-year fixed deposit rate: 7.25% per year."},
]


def ensure_sample_data() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name, rows in (("bank_pages.json", _PAGES), ("changes.json", _CHANGES)):
        path = DATA_DIR / name
        if not path.exists():
            path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_json(name: str) -> list:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def secs(hhmmss: str) -> int:
    h, m, s = (int(x) for x in hhmmss.split(":"))
    return h * 3600 + m * 60 + s


# =============================================================================
# 1. Documents, a small search, and a stand-in for the LLM
# =============================================================================
STOP = set("a an the is are am of on in to for do i get my what whats how much does it at by with".split())
SYNONYMS = {"fd": ["fixed", "deposit"], "interest": ["rate"], "rates": ["rate"], "charge": ["charges"],
            "fee": ["charges"], "fees": ["charges"], "loans": ["loan"]}


def words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower().replace("'", "")):
        out += SYNONYMS.get(w, [w])
    return [w for w in out if w not in STOP]


class DocStore:
    """The source of truth: current text and version of every document."""

    def __init__(self, pages: list) -> None:
        self.docs: Dict[str, Tuple[int, str]] = {p["doc_id"]: (p["version"], p["text"]) for p in pages}

    def version(self, doc_id: str) -> int:
        return self.docs[doc_id][0]

    def update(self, doc_id: str, version: int, text: str) -> None:
        self.docs[doc_id] = (version, text)

    def chunks(self) -> List[Tuple[str, int, str]]:
        out = []
        for doc_id, (version, text) in self.docs.items():
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            out += [(doc_id, version, l) for l in lines[1:]]
        return out


def search(store: DocStore, question: str) -> Tuple[str, int, str]:
    """BM25 over the current chunks. Returns (doc_id, version, chunk)."""
    docs = store.chunks()
    toks = [Counter(words(c)) for _, _, c in docs]
    avg = sum(sum(t.values()) for t in toks) / len(toks)
    best, best_s = docs[0], -1.0
    for d, tf in zip(docs, toks):
        s = 0.0
        for w in set(words(question)):
            df = sum(1 for t in toks if w in t)
            if tf[w]:
                idf = math.log(1 + (len(toks) - df + 0.5) / (df + 0.5))
                s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * sum(tf.values()) / avg))
        if s > best_s:
            best, best_s = d, s
    return best


def llm_answer(store: DocStore, question: str) -> Tuple[str, Dict[str, int]]:
    """Stand-in for the LLM: answers from the top chunk. Returns the answer and its sources with versions."""
    doc_id, version, chunk = search(store, question)
    return chunk, {doc_id: version}


# =============================================================================
# 2. The semantic cache: similar questions share an entry
# =============================================================================
def similarity(q1: str, q2: str) -> float:
    """In production you'd compare embeddings. Word overlap keeps the demo simple."""
    a, b = set(words(q1)), set(words(q2))
    return len(a & b) / len(a | b) if a and b else 0.0


class Entry:
    def __init__(self, question: str, answer: str, sources: Dict[str, int], created: int, scope: str) -> None:
        self.question, self.answer, self.sources = question, answer, sources
        self.created, self.scope = created, scope


class SemanticCache:
    def __init__(self, store: DocStore) -> None:
        self.store = store
        self.entries: Dict[int, Entry] = {}
        self.deps: Dict[str, Set[int]] = {}           # dependency index: doc_id -> entry ids
        self.next_id = 1
        self.hits = self.misses = 0

    def _match(self, question: str, scope: str) -> Optional[int]:
        best, best_s = None, MATCH_THRESHOLD
        for eid, e in self.entries.items():
            s = similarity(question, e.question)
            if e.scope == scope and s >= best_s:
                best, best_s = eid, s
        return best

    def put(self, question: str, answer: str, sources: Dict[str, int], now: int, scope: str = "public") -> int:
        eid = self.next_id
        self.next_id += 1
        self.entries[eid] = Entry(question, answer, sources, now, scope)
        for doc_id in sources:                         # remember who depends on which document
            self.deps.setdefault(doc_id, set()).add(eid)
        return eid

    def _remove(self, eid: int) -> None:
        e = self.entries.pop(eid, None)
        for doc_id in (e.sources if e else {}):
            self.deps.get(doc_id, set()).discard(eid)

    def invalidate_document(self, doc_id: str) -> int:
        """A change event: delete exactly the entries that depend on this document."""
        ids = list(self.deps.pop(doc_id, set()))
        for eid in ids:
            self._remove(eid)
        return len(ids)

    def get(self, question: str, scope: str = "public") -> Optional[Entry]:
        eid = self._match(question, scope)
        if eid is None:
            self.misses += 1
            return None
        e = self.entries[eid]
        for doc_id, v in e.sources.items():            # validate on read: one fast version lookup
            if self.store.version(doc_id) != v:
                self._remove(eid)
                self.misses += 1
                return None
        self.hits += 1
        return e

    def safe_put(self, question: str, answer: str, sources: Dict[str, int], now: int,
                 scope: str = "public") -> bool:
        """Guard the race: never cache an answer built from a version that is no longer current."""
        if any(self.store.version(d) != v for d, v in sources.items()):
            return False
        self.put(question, answer, sources, now, scope)
        return True


class NaiveCache:
    """Same matching, but it only knows the question and a 24 hour expiry."""

    def __init__(self) -> None:
        self.entries: List[Tuple[str, str, int]] = []
        self.hits = self.misses = 0

    def get(self, question: str, now: int) -> Optional[str]:
        for q, answer, created in self.entries:
            if similarity(question, q) >= MATCH_THRESHOLD and now - created < NAIVE_TTL_SEC:
                self.hits += 1
                return answer
        self.misses += 1
        return None

    def put(self, question: str, answer: str, now: int) -> None:
        self.entries.append((question, answer, now))


# =============================================================================
# 3. One request through each pipeline
# =============================================================================
def ask_fixed(cache: SemanticCache, question: str, now: int) -> Tuple[str, str]:
    e = cache.get(question)
    if e:
        return e.answer, "cache hit"
    answer, sources = llm_answer(cache.store, question)
    cache.safe_put(question, answer, sources, now)
    return answer, "miss -> searched again"


def ask_naive(cache: NaiveCache, store: DocStore, question: str, now: int) -> Tuple[str, str]:
    hit = cache.get(question, now)
    if hit:
        return hit, "cache hit"
    answer, _ = llm_answer(store, question)
    cache.put(question, answer, now)
    return answer, "miss"


# =============================================================================
# 4. Rate change day: run both caches side by side
# =============================================================================
QUESTIONS_0900 = [
    "What's the one-year fixed deposit rate?",
    "What are the savings account charges?",
    "What is the home loan interest rate?",
]
PARAPHRASE_1010 = "What interest do I get on a one-year FD?"


def main() -> str:
    ensure_sample_data()
    pages, changes = load_json("bank_pages.json"), load_json("changes.json")
    log: List[str] = []
    say = lambda s="": (print(s), log.append(s))

    store = DocStore(pages)
    fixed, naive = SemanticCache(store), NaiveCache()

    say("=== 09:00  Three customers ask; both caches store the answers ===")
    for q in QUESTIONS_0900:
        a, _ = ask_naive(naive, store, q, secs("09:00:00"))
        ask_fixed(fixed, q, secs("09:00:00"))
        say(f"Q: {q}\n   -> {a}")
    for eid, e in fixed.entries.items():
        src = ", ".join(f"{d} v{v}" for d, v in e.sources.items())
        say(f"   cached #{eid}: sources {src}")

    # A slow request starts at 09:59 and reads fd-rates v4 ...
    slow_q = "What is the one-year FD rate today?"
    slow_answer, slow_sources = llm_answer(store, slow_q)

    say("\n=== 10:00  The bank revises the one-year FD rate ===")
    for c in changes:
        old = store.version(c["doc_id"])
        store.update(c["doc_id"], c["version"], c["text"])   # the index is updated too (episode 2)
        say(f"  {c['at']}  {c['doc_id']}  v{old} -> v{c['version']}")
        say("  Naive cache: does nothing (waits for the 24 hour expiry)")
        removed = fixed.invalidate_document(c["doc_id"])
        say(f"  Fixed cache: invalidated {removed} entry, kept {len(fixed.entries)}")

    say("\n=== 10:00:03  The slow request finishes ===")
    ok = fixed.safe_put(slow_q, slow_answer, slow_sources, secs("10:00:03"))
    used = ", ".join(f"{d} v{v}" for d, v in slow_sources.items())
    say(f"  It used {used}; current is v{store.version('fd-rates')}. "
        f"safe_put: {'cached' if ok else 'REFUSED (would write an old answer back)'}")

    now = secs("10:10:00")
    say(f"\n=== 10:10  A customer asks in different words ===\nQ: {PARAPHRASE_1010}")
    a, how = ask_naive(naive, store, PARAPHRASE_1010, now)
    naive_stale = 1 if a != llm_answer(store, PARAPHRASE_1010)[0] else 0
    say(f"   Naive: {a}  ({how}, {'WRONG' if naive_stale else 'ok'})")
    a, how = ask_fixed(fixed, PARAPHRASE_1010, now)
    fixed_stale = 1 if a != llm_answer(store, PARAPHRASE_1010)[0] else 0
    say(f"   Fixed: {a}  ({how})")

    say("\n=== 10:10  The other two questions ===")
    for q in QUESTIONS_0900[1:]:
        a, how = ask_fixed(fixed, q, now)
        say(f"Q: {q}\n   Fixed: {a}  ({how})")

    stale = sum(1 for e in fixed.entries.values()
                if any(store.version(d) != v for d, v in e.sources.items()))
    say("\n=== Cache report ===")
    say(f"Fixed cache: hits {fixed.hits}, misses {fixed.misses}, stale answers served: {fixed_stale}, stale entries left: {stale}")
    say(f"Naive cache: hits {naive.hits}, misses {naive.misses}, stale answers served: {naive_stale}")
    say("Kept the speed, lost only what changed: 1 of 3 answers invalidated")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "cache_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    state = [{"question": e.question, "answer": e.answer, "sources": e.sources} for e in fixed.entries.values()]
    (OUTPUT_DIR / "cache_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    say(f"\nSaved: {OUTPUT_DIR / 'cache_report.txt'}")
    return "\n".join(log)


if __name__ == "__main__":
    main()
