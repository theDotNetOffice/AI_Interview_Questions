"""
DotNet Office - AI Interview Masterclass - Episode 4
Why Your Embedding Bill Hits $20K a Month | Re-Embed Only What Changed

An embedding depends only on the model and the exact text. Same model, same text,
same vector, so you never need to pay for it twice. This file shows how:
  - an embedding cache keyed by hash(model name + model version + cleaned text)
  - a whole-page hash, so unchanged pages are skipped without any work
  - chunks split at headings and paragraphs, each with a stable ID (page + section)
  - vectors for removed text are deleted
  - a model upgrade is a planned rebuild into a new index, then an alias swap
and compares it with a naive pipeline that re-embeds every chunk on every run.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_reembed_only_changes.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/embedding_report.txt   the full log you see in the console
        output/vector_store.json      the chunks left in the index, with their cache keys

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
DEMO_PRICE_PER_1K_TOKENS = 0.02        # a made-up demo price, only to compare runs
FIXED_WINDOW_WORDS = 30                # window size for the fixed-size chunking demo


# =============================================================================
# 0. Sample dataset: help-centre pages from a demo company, on day 1 and day 2
# =============================================================================
_DAY1 = {
    "returns": "# Returns\n## Return window\nYou can return most items within 30 days of delivery. "
               "Items must be unused and in their original packaging.\n"
               "## Refund time\nRefunds reach your original payment method within 5 to 7 working days "
               "after we receive the item.\n"
               "## Items you cannot return\nGift cards, opened software and personal care items cannot be returned.",
    "shipping": "# Shipping\n## Delivery times\nStandard delivery takes 3 to 5 working days in most cities. "
                "Remote areas can take up to 8 working days.\n"
                "## Shipping charges\nShipping is free on orders above Rs 999. Smaller orders pay a flat Rs 79.\n"
                "## Tracking\nYou get a tracking link by SMS and email as soon as your order leaves the warehouse. "
                "The link updates every few hours until delivery.\n"
                "## Missed delivery\nIf you miss a delivery, the courier tries again the next working day. "
                "After three failed attempts the order goes back to the warehouse and you get a full refund.",
    "payments": "# Payments\n## Payment methods\nWe accept cards, UPI, net banking and cash on delivery.\n"
                "## Failed payments\nIf money left your account but the order failed, it comes back within 3 working days.",
    "warranty": "# Warranty\n## Electronics warranty\nElectronics carry a one-year manufacturer warranty.\n"
                "## How to claim\nRaise a claim from My Orders and attach a photo of the fault.",
    "gift-cards": "# Gift cards\n## Using a gift card\nEnter the gift card code at checkout. "
                  "Gift cards are valid for one year.\n"
                  "## Balance\nCheck the remaining balance under My Account.",
}
_DAY2 = dict(_DAY1)
# one paragraph edited
_DAY2["returns"] = _DAY1["returns"].replace("within 5 to 7 working days", "within 3 to 5 working days")
# one page added
_DAY2["exchanges"] = ("# Exchanges\n## Size exchange\nYou can exchange clothes and shoes for another size within 15 days.\n"
                      "## How to exchange\nChoose Exchange in My Orders and we pick up the old item when we deliver the new one.")
# one page removed
del _DAY2["gift-cards"]
# the shift demo: one sentence inserted near the top of a long page
_SHIFT_SENTENCE = "During festival sales, add 2 extra days. "


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the two days of pages, if they aren't there yet."""
    for day, pages in (("day1", _DAY1), ("day2", _DAY2)):
        d = folder / day
        if not d.exists():
            d.mkdir(parents=True)
            for page_id, text in pages.items():
                (d / f"{page_id}.md").write_text(text + "\n", encoding="utf-8")


def load_pages(folder: Path) -> Dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


# =============================================================================
# 1. A stand-in embedding model that counts every token it is asked to embed
# =============================================================================
class DemoEmbeddingModel:
    def __init__(self, name: str = "demo-embed", version: str = "1", dims: int = 16):
        self.name, self.version, self.dims = name, version, dims
        self.tokens_embedded = 0
        self.calls = 0

    def embed(self, text: str) -> List[float]:
        self.calls += 1
        self.tokens_embedded += count_tokens(text)
        vec = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(f"{self.version}:{word}".encode()).hexdigest(), 16)
            vec[h % self.dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 4) for v in vec]


def count_tokens(text: str) -> int:
    return len(re.findall(r"\S+", text))


# =============================================================================
# 2. The chunker: split at headings and paragraphs, with stable IDs
# =============================================================================
def chunk_by_headings(page_id: str, text: str) -> List[Tuple[str, str]]:
    """Return (chunk_id, chunk_text). The ID is the page ID plus its section."""
    chunks, title, section, body = [], "", None, []

    def flush():
        if section and body:
            slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
            chunks.append((f"{page_id}#{slug}", f"{title} > {section}\n" + " ".join(body)))

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            section, body = line[3:].strip(), []
        elif line.startswith("# "):
            title = line[2:].strip()
        elif line.strip():
            body.append(line.strip())
    flush()
    return chunks


def chunk_fixed_size(page_id: str, text: str, words: int = FIXED_WINDOW_WORDS) -> List[Tuple[str, str]]:
    """The fragile way: cut every N words. One inserted sentence shifts every chunk after it."""
    w = re.findall(r"\S+", re.sub(r"^#+ ", "", text, flags=re.M))
    return [(f"{page_id}@{i // words}", " ".join(w[i:i + words])) for i in range(0, len(w), words)]


# =============================================================================
# 3. The cache key: hash of model name + model version + cleaned text
# =============================================================================
def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def cache_key(model: DemoEmbeddingModel, text: str) -> str:
    raw = f"{model.name}|{model.version}|{clean(text)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def page_hash(text: str) -> str:
    return hashlib.sha256(clean(text).encode("utf-8")).hexdigest()[:16]


# =============================================================================
# 4. The smart pipeline: embedding cache + page hashes + stable chunk IDs
# =============================================================================
class SmartPipeline:
    def __init__(self, model: DemoEmbeddingModel, index_name: str = "help_v1"):
        self.model = model
        self.index_name = index_name
        self.cache: Dict[str, List[float]] = {}          # cache key -> vector
        self.index: Dict[str, dict] = {}                  # chunk_id -> {key, vector, text}
        self.page_hashes: Dict[str, str] = {}             # page_id -> hash of the whole page
        self.stats = {"pages_skipped": 0, "embedded": 0, "reused": 0, "deleted": 0}

    def embed_chunks(self, chunks: List[Tuple[str, str]]) -> Dict[str, dict]:
        out = {}
        for chunk_id, text in chunks:
            key = cache_key(self.model, text)
            if key in self.cache:                          # same model, same text: reuse
                self.stats["reused"] += 1
            else:                                          # only a miss calls the model
                self.cache[key] = self.model.embed(clean(text))
                self.stats["embedded"] += 1
            out[chunk_id] = {"key": key, "vector": self.cache[key], "text": clean(text)}
        return out

    def sync_document(self, page_id: str, text: str, chunker=chunk_by_headings) -> None:
        h = page_hash(text)
        if self.page_hashes.get(page_id) == h:             # page unchanged: no work at all
            self.stats["pages_skipped"] += 1
            return
        new = self.embed_chunks(chunker(page_id, text))
        for chunk_id in [c for c in self.index if self._page(c) == page_id and c not in new]:
            del self.index[chunk_id]                       # text that is gone
            self.stats["deleted"] += 1
        self.index.update(new)
        self.page_hashes[page_id] = h

    def remove_document(self, page_id: str) -> None:
        for chunk_id in [c for c in self.index if self._page(c) == page_id]:
            del self.index[chunk_id]
            self.stats["deleted"] += 1
        self.page_hashes.pop(page_id, None)

    def sync_all(self, pages: Dict[str, str], chunker=chunk_by_headings) -> None:
        for page_id, text in pages.items():
            self.sync_document(page_id, text, chunker)
        for page_id in [p for p in self.page_hashes if p not in pages]:
            self.remove_document(page_id)

    @staticmethod
    def _page(chunk_id: str) -> str:
        return re.split(r"[#@]", chunk_id)[0]


# =============================================================================
# 5. For comparison: a naive pipeline that re-embeds everything, every run
# =============================================================================
class NaivePipeline:
    def __init__(self, model: DemoEmbeddingModel):
        self.model = model
        self.index: Dict[str, dict] = {}

    def sync_all(self, pages: Dict[str, str]) -> None:
        self.index = {}
        for page_id, text in pages.items():
            for chunk_id, chunk in chunk_by_headings(page_id, text):
                self.index[chunk_id] = {"vector": self.model.embed(clean(chunk)), "text": clean(chunk)}


# =============================================================================
# 6. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


def cost(tokens: int) -> float:
    return tokens / 1000 * DEMO_PRICE_PER_1K_TOKENS


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    day1, day2 = load_pages(DATA_DIR / "day1"), load_pages(DATA_DIR / "day2")
    naive_model, smart_model = DemoEmbeddingModel(), DemoEmbeddingModel()
    naive, smart = NaivePipeline(naive_model), SmartPipeline(smart_model)
    rows = []

    def run(label, fn_naive, fn_smart):
        n0, s0 = naive_model.tokens_embedded, smart_model.tokens_embedded
        nc, sc = naive_model.calls, smart_model.calls
        fn_naive()
        fn_smart()
        rows.append((label, naive_model.calls - nc, naive_model.tokens_embedded - n0,
                     smart_model.calls - sc, smart_model.tokens_embedded - s0))

    say("=== Day 1: first run, nothing exists yet ===")
    run("Day 1", lambda: naive.sync_all(day1), lambda: smart.sync_all(day1))
    say(f"Naive pipeline: embedded {rows[-1][1]} chunks")
    say(f"Our pipeline:   embedded {rows[-1][3]} chunks   (same: nothing is cached yet)")

    say()
    say("=== Day 2: one paragraph edited, one page added, one page removed ===")
    smart.stats = dict.fromkeys(smart.stats, 0)
    before = {c: v["key"] for c, v in smart.index.items()}
    run("Day 2", lambda: naive.sync_all(day2), lambda: smart.sync_all(day2))
    say(f"Naive pipeline: embedded {rows[-1][1]} chunks again")
    say(f"Our pipeline:   skipped {smart.stats['pages_skipped']} unchanged pages, "
        f"embedded {smart.stats['embedded']} chunks, deleted {smart.stats['deleted']} vectors")
    say("  embedded: " + ", ".join(c for c, v in smart.index.items() if before.get(c) != v["key"]))
    say("  deleted:  " + ", ".join(c for c in before if c not in smart.index))

    say()
    say("=== The shift problem: one sentence added near the top of 'shipping' ===")
    shifted = day2["shipping"].replace("Standard delivery", _SHIFT_SENTENCE + "Standard delivery")
    for name, chunker in (("Fixed-size windows ", chunk_fixed_size), ("Heading-based     ", chunk_by_headings)):
        p = SmartPipeline(DemoEmbeddingModel())
        p.sync_document("shipping", day2["shipping"], chunker)
        before = p.stats["embedded"]
        p.sync_document("shipping", shifted, chunker)
        changed = p.stats["embedded"] - before
        say(f"{name}: {changed} of {len(chunker('shipping', shifted))} chunks changed and were re-embedded")

    say()
    say("=== Model upgrade: demo-embed version 1 -> 2 ===")
    new_model = DemoEmbeddingModel(version="2")
    rebuild = SmartPipeline(new_model, index_name="help_v2")
    rebuild.cache = smart.cache                            # same cache, but the keys no longer match
    rebuild.sync_all(day2)
    rows.append(("Model upgrade (once)", None, None, new_model.calls, new_model.tokens_embedded))
    say(f"Every key changed: {rebuild.stats['reused']} cache hits, {rebuild.stats['embedded']} chunks embedded "
        f"into a new index '{rebuild.index_name}'")
    alias = {"help": rebuild.index_name}
    say(f"Alias 'help' now points to {alias['help']}. That's the planned rebuild, not a nightly accident.")

    say()
    say("=== Report: tokens embedded and demo cost per run ===")
    say(f"{'Run':<22}{'Naive chunks':>13}{'Naive tokens':>14}{'Naive cost':>12}"
        f"{'Our chunks':>12}{'Our tokens':>12}{'Our cost':>10}")
    for label, nc, nt, sc, st in rows:
        n = f"{nc:>13}{nt:>14}{'$%.4f' % cost(nt):>12}" if nc is not None else f"{'-':>13}{'-':>14}{'-':>12}"
        say(f"{label:<22}{n}{sc:>12}{st:>12}{'$%.4f' % cost(st):>10}")
    say()
    say(f"Day 2 saving: our pipeline embedded {rows[1][4]} tokens instead of {rows[1][2]} "
        f"({100 * rows[1][4] / rows[1][2]:.0f}% of the naive cost).")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "embedding_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    state = {"index": smart.index_name, "chunks": {c: {"key": v["key"], "text": v["text"]} for c, v in smart.index.items()}}
    (OUTPUT_DIR / "vector_store.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'embedding_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
