"""
DotNet Office - AI Interview Masterclass - Episode 1
Why Weekly Knowledge Base Updates Break RAG Systems | How to Ship Updates Safely

Every update earns its way to users through three gates, and can always be undone:
  Gate 1  Is the data clean?             cheap checks on the pages
  Gate 2  Are the answers still right?   golden set score, compared with live
  Gate 3  Do real users agree?           10% of users try it first
  Fail any gate: users keep the index they already have.
  Pass all three: move the pointer, and keep last week's index so you can undo it.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_safe_kb_updates.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/release_report.txt   the full log you see in the console
        output/indexes/w10.json ... one file per index version
        output/aliases.json         which version "kb-live" points to, with history

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Every path is relative to this file, so it runs the same from any IDE or folder.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
ALIAS = "kb-live"


# =============================================================================
# 0. Sample dataset: a small help centre for a demo shop, in three versions
# =============================================================================
_PAGES = {
    "refund_policy": (
        "# Refund policy\n"
        "You can ask for a refund within 30 days of delivery.\n"
        "Refunds go back to the original payment method within 5 to 7 business days.\n"
        "Gift cards and downloadable software cannot be refunded.\n"
    ),
    "shipping_old": (
        "# Shipping\n"
        "Standard delivery takes 3 to 5 business days.\n"
        "Express delivery takes 1 to 2 business days and costs 99 rupees.\n"
        "Orders above 499 rupees ship for free with standard delivery.\n"
    ),
    "shipping_new": (
        "# Shipping\n"
        "Standard delivery takes 2 to 4 business days.\n"
        "Express delivery takes 1 day in metro cities and costs 99 rupees.\n"
        "Orders above 499 rupees ship for free with standard delivery.\n"
    ),
    "shipping_very_old_copy": (
        "# Shipping (old)\n"
        "Standard delivery takes 5 to 7 business days.\n"
        "Express delivery is not available.\n"
    ),
    "warranty": (
        "# Warranty\n"
        "Electronics come with a 1 year manufacturer warranty.\n"
        "To claim the warranty, keep the invoice and contact support with the order number.\n"
        "Physical damage and water damage are not covered by the warranty.\n"
    ),
    "account": (
        "# Account and password\n"
        "To reset your password, open Settings, choose Security and tap Forgot password.\n"
        "A reset link is sent to your registered email and expires after 15 minutes.\n"
        "You can delete your account from Settings, Privacy, Delete account.\n"
    ),
    "payments": (
        "# Payments\n"
        "We accept UPI, credit cards, debit cards and net banking.\n"
        "Cash on delivery is available for orders below 10000 rupees.\n"
        "EMI is available on credit cards for orders above 3000 rupees.\n"
    ),
    # A broken PDF export: the title survived, the text did not.
    "refund_policy_broken_pdf": "# Refund policy\n\n\n",
}

SAMPLE_KB = {
    # w10: live today
    "kb_w10": {
        "refund_policy.md": _PAGES["refund_policy"],
        "shipping.md": _PAGES["shipping_old"],
        "warranty.md": _PAGES["warranty"],
        "account.md": _PAGES["account"],
        "payments.md": _PAGES["payments"],
    },
    # w11: this week's update with two quiet mistakes
    "kb_w11": {
        "refund_policy.md": _PAGES["refund_policy_broken_pdf"],     # mistake 1: empty after parsing
        "shipping.md": _PAGES["shipping_new"],
        "shipping_old_copy.md": _PAGES["shipping_very_old_copy"],   # mistake 2: old copy uploaded again
        "warranty.md": _PAGES["warranty"],
        "account.md": _PAGES["account"],
        "payments.md": _PAGES["payments"],
    },
    # w11_fixed: the same update, fixed
    "kb_w11_fixed": {
        "refund_policy.md": _PAGES["refund_policy"],
        "shipping.md": _PAGES["shipping_new"],
        "warranty.md": _PAGES["warranty"],
        "account.md": _PAGES["account"],
        "payments.md": _PAGES["payments"],
    },
}

# Questions where we already know the right page and a fact the answer must contain.
SAMPLE_GOLDEN_SET = [
    {"question": "How many days do I have to ask for a refund?", "expected_doc": "refund_policy", "must_contain": "30 days"},
    {"question": "When will my refund money come back?", "expected_doc": "refund_policy", "must_contain": "5 to 7 business days"},
    {"question": "Can I get a refund on a gift card?", "expected_doc": "refund_policy", "must_contain": "cannot be refunded"},
    {"question": "How long does standard delivery take?", "expected_doc": "shipping", "must_contain": "standard delivery takes"},
    {"question": "How much does express delivery cost?", "expected_doc": "shipping", "must_contain": "99 rupees"},
    {"question": "Is water damage covered by the warranty?", "expected_doc": "warranty", "must_contain": "not covered"},
    {"question": "How do I reset my password?", "expected_doc": "account", "must_contain": "forgot password"},
    {"question": "Is cash on delivery available?", "expected_doc": "payments", "must_contain": "cash on delivery"},
]


def create_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the sample dataset to disk once, so you can open and edit the files."""
    for version, files in SAMPLE_KB.items():
        version_dir = folder / version
        version_dir.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            path = version_dir / name
            if not path.exists():
                path.write_text(text, encoding="utf-8")
    golden = folder / "golden_set.json"
    if not golden.exists():
        golden.write_text(json.dumps(SAMPLE_GOLDEN_SET, indent=2), encoding="utf-8")


# =============================================================================
# 1. Documents and chunks
# =============================================================================
@dataclass(frozen=True)
class Chunk:
    doc_id: str   # file name without .md, for example "refund_policy"
    title: str    # the "# " heading of the page
    text: str     # one line of the page


def load_documents(folder: Path) -> Dict[str, str]:
    """Return {doc_id: text} for every .md file in a knowledge base folder."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {folder}")
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


def chunk_document(doc_id: str, text: str) -> List[Chunk]:
    """One chunk per non-empty line, keeping the page title with each chunk.
    Real systems use token-based chunks with overlap; one line keeps the demo readable."""
    title, chunks = doc_id, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            continue
        chunks.append(Chunk(doc_id, title, line))
    return chunks


# =============================================================================
# 2. A small BM25 keyword index, saved as one file per version
#    (production: vector or hybrid search; the three gates are the same)
# =============================================================================
STOP_WORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "my", "to", "of", "on", "for",
    "and", "or", "in", "how", "what", "when", "can", "will", "it", "be", "by", "with",
    "you", "your", "get", "much", "long", "many",
}


def tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


class KnowledgeIndex:
    def __init__(self, version: str, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.version, self.chunks, self.k1, self.b = version, chunks, k1, b
        self._tokens = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self._avg_len = sum(map(len, self._tokens)) / max(len(self._tokens), 1)
        n = len(chunks)
        df = Counter(w for toks in self._tokens for w in set(toks))
        self._idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int = 3) -> List[Tuple[Chunk, float]]:
        q = tokenize(query)
        results = []
        for chunk, toks in zip(self.chunks, self._tokens):
            tf, score = Counter(toks), 0.0
            for w in q:
                if w in tf:
                    norm = tf[w] + self.k1 * (1 - self.b + self.b * len(toks) / self._avg_len)
                    score += self._idf[w] * tf[w] * (self.k1 + 1) / norm
            if score > 0:
                results.append((chunk, score))
        results.sort(key=lambda r: r[1], reverse=True)
        return results[:k]

    def save(self, index_dir: Path) -> Path:
        """Each version is its own file. An existing version is never overwritten."""
        index_dir.mkdir(parents=True, exist_ok=True)
        path = index_dir / f"{self.version}.json"
        if path.exists():
            raise FileExistsError(f"Index {self.version} already exists. Build a new version instead.")
        data = {"version": self.version, "chunks": [asdict(c) for c in self.chunks]}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, index_dir: Path, version: str) -> "KnowledgeIndex":
        data = json.loads((index_dir / f"{version}.json").read_text(encoding="utf-8"))
        return cls(data["version"], [Chunk(**c) for c in data["chunks"]])


def build_index(version: str, kb_folder: Path) -> Tuple[KnowledgeIndex, Dict[str, str]]:
    docs = load_documents(kb_folder)
    chunks = [c for doc_id, text in docs.items() for c in chunk_document(doc_id, text)]
    return KnowledgeIndex(version, chunks), docs


# =============================================================================
# 3. Data checks: cheap, fast, and they catch the boring failures
# =============================================================================
def _title_of(text: str) -> str:
    first = next((l for l in text.splitlines() if l.startswith("# ")), "")
    return re.sub(r"\(.*?\)", "", first[2:]).strip().lower()


def data_checks(new_docs: Dict[str, str], live_docs: Dict[str, str], max_drop: float = 0.10) -> List[str]:
    problems = []
    for doc_id, text in new_docs.items():
        if not chunk_document(doc_id, text):
            problems.append(f"EMPTY: '{doc_id}' has no text after parsing")
    for doc_id in sorted(set(live_docs) - set(new_docs)):
        problems.append(f"MISSING: '{doc_id}' was live last week and is gone now")
    if live_docs and len(new_docs) < len(live_docs) * (1 - max_drop):
        problems.append(f"SHRINK: {len(live_docs)} docs -> {len(new_docs)} docs")
    seen: Dict[str, str] = {}
    for doc_id, text in sorted(new_docs.items()):
        title = _title_of(text)
        if title and title in seen:
            problems.append(f"DUPLICATE: '{doc_id}' looks like a copy of '{seen[title]}'")
        else:
            seen[title] = doc_id
    return problems


# =============================================================================
# 4. Golden set evaluation
# =============================================================================
@dataclass
class EvalResult:
    version: str
    passed: int
    total: int
    failures: List[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.passed / self.total if self.total else 0.0


def evaluate(index: KnowledgeIndex, golden_set: List[dict]) -> EvalResult:
    """Pass = the top chunk comes from the expected page AND contains the expected fact.
    Production adds an LLM-as-judge for the final answer; retrieval is checked first,
    because a wrong chunk can never produce a right answer."""
    result = EvalResult(index.version, 0, len(golden_set))
    for case in golden_set:
        hits = index.search(case["question"], k=1)
        if not hits:
            result.failures.append(f"{case['question']} -> nothing found")
            continue
        top = hits[0][0]
        if top.doc_id == case["expected_doc"] and case["must_contain"].lower() in top.text.lower():
            result.passed += 1
        else:
            result.failures.append(f"{case['question']} -> got '{top.doc_id}': {top.text}")
    return result


# =============================================================================
# 5. Three gates, and a pointer that can always go back
# =============================================================================
@dataclass
class GateDecision:
    approved: bool
    reason: str


def release_gate(candidate: EvalResult, live: EvalResult, data_problems: List[str],
                 tolerance: float = 0.0) -> GateDecision:
    """Ship only if the data is clean AND the candidate is at least as good as LIVE."""
    if data_problems:
        return GateDecision(False, f"blocked by {len(data_problems)} data problem(s)")
    if candidate.score + tolerance < live.score:
        return GateDecision(False, f"golden set {candidate.score:.0%} < live {live.score:.0%}")
    return GateDecision(True, f"golden set {candidate.score:.0%} >= live {live.score:.0%}")


def canary_bucket(user_id: str, percent: int) -> bool:
    """Hashing the user ID keeps each user on the same version on every request."""
    return int(hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:8], 16) % 100 < percent


class AliasStore:
    """'kb-live' -> 'w10'. The app only ever asks for 'kb-live'."""

    def __init__(self, path: Path):
        self.path = path
        if not path.exists():
            self._write({"aliases": {}, "history": []})

    def _read(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        # Write a temp file, then replace in one step: nobody reads a half-written file.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)

    def get(self, alias: str) -> Optional[str]:
        return self._read()["aliases"].get(alias)

    def swap(self, alias: str, version: str) -> Optional[str]:
        data = self._read()
        previous = data["aliases"].get(alias)
        data["aliases"][alias] = version
        data["history"].append({"alias": alias, "from": previous, "to": version})
        self._write(data)
        return previous

    def rollback(self, alias: str) -> str:
        data = self._read()
        last = next((h for h in reversed(data["history"]) if h["alias"] == alias), None)
        if last is None or last["from"] is None:
            raise RuntimeError(f"No earlier version to roll back to for '{alias}'")
        self.swap(alias, last["from"])
        return last["from"]


# =============================================================================
# 6. The demo: a bad week 11, the corrected week 11, then an undo
# =============================================================================
class Report:
    """Prints to the console and keeps a copy for output/release_report.txt."""

    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def ask_bot(store: AliasStore, index_dir: Path, question: str) -> str:
    """What the chatbot does on every request: resolve the alias, then search."""
    version = store.get(ALIAS)
    hits = KnowledgeIndex.load(index_dir, version).search(question, k=1)
    return f"[{version}] {hits[0][0].text}" if hits else f"[{version}] I don't know."


def try_release(log: Report, store: AliasStore, version: str, golden: List[dict],
                data_dir: Path, index_dir: Path) -> bool:
    log(f"\n=== New weekly index: {version} (users still read {store.get(ALIAS)}) ===")
    candidate, new_docs = build_index(version, data_dir / f"kb_{version}")
    candidate.save(index_dir)

    live_version = store.get(ALIAS)
    live_index = KnowledgeIndex.load(index_dir, live_version)
    _, live_docs = build_index(live_version, data_dir / f"kb_{live_version}")

    problems = data_checks(new_docs, live_docs)
    log("Gate 1, clean data: " + ("all clear" if not problems else f"{len(problems)} problem(s)"))
    for p in problems:
        log(f"  - {p}")

    cand_eval, live_eval = evaluate(candidate, golden), evaluate(live_index, golden)
    log(f"Gate 2, right answers: live {live_version} = {live_eval.score:.0%}, "
        f"candidate {version} = {cand_eval.score:.0%}")
    for f in cand_eval.failures:
        log(f"  FAIL {f}")

    decision = release_gate(cand_eval, live_eval, problems)
    if not decision.approved:
        log(f"STOPPED: {decision.reason}. Users keep {live_version}.")
        return False

    in_canary = sum(canary_bucket(f"user-{i}", 10) for i in range(10_000))
    log(f"Gate 3, real users: {in_canary} of 10,000 ({in_canary / 100:.1f}%) try {version} first")
    log("  (in production you watch their signals for hours or a day before moving on)")
    previous = store.swap(ALIAS, version)
    log(f"All three gates passed. {ALIAS}: {previous} -> {version}")
    return True


def main() -> None:
    create_sample_data(DATA_DIR)
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)       # fresh results on every run
    index_dir = OUTPUT_DIR / "indexes"
    index_dir.mkdir(parents=True)
    golden = json.loads((DATA_DIR / "golden_set.json").read_text(encoding="utf-8"))
    store = AliasStore(OUTPUT_DIR / "aliases.json")
    log = Report()

    log("DotNet Office - AI Interview Masterclass - Episode 1")
    log("Safe weekly knowledge base updates for RAG\n")

    # Today: the week 10 index is live.
    build_index("w10", DATA_DIR / "kb_w10")[0].save(index_dir)
    store.swap(ALIAS, "w10")
    log(f"Live today: {store.get(ALIAS)}")
    log("Bot: " + ask_bot(store, index_dir, "How many days do I have to ask for a refund?"))

    # Week 11: a bad update. It stops at gate 1; users never see it.
    try_release(log, store, "w11", golden, DATA_DIR, index_dir)
    log("Bot: " + ask_bot(store, index_dir, "How many days do I have to ask for a refund?"))

    # Week 11 again, fixed. It passes all three gates.
    try_release(log, store, "w11_fixed", golden, DATA_DIR, index_dir)
    log("Bot: " + ask_bot(store, index_dir, "How long does standard delivery take?"))

    # Users report a problem? One pointer change.
    log("\n=== Users report a problem: undo ===")
    log(f"{ALIAS} points to {store.rollback(ALIAS)} again. w11_fixed is kept for debugging.")
    log("Bot: " + ask_bot(store, index_dir, "How long does standard delivery take?"))

    report_path = OUTPUT_DIR / "release_report.txt"
    log(f"\nSaved: {report_path.relative_to(HERE)}, {(OUTPUT_DIR / 'aliases.json').relative_to(HERE)}, "
        f"and one index file per version in {index_dir.relative_to(HERE)}")
    log.save(report_path)


if __name__ == "__main__":
    main()
