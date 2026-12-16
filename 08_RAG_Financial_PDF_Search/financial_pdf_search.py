"""
DotNet Office - AI Interview Masterclass - Episode 8
Why Vector Search Struggles With Financial PDFs | Choosing the Right Search for RAG

A financial PDF is a table pretending to be text. When the text is pulled out, a number
loses its row label and its column header, periods like "Q2 FY24" and "Q2 FY25" look
almost the same, and the same words (revenue, profit, segment) are everywhere.
This file compares four ways to answer numeric questions from two quarterly reports:
  1. naive: fixed-size text chunks + vector search
  2. parsed table rows + vector search
  3. parsed table rows + hybrid search (BM25 + vector, merged with rank fusion)
  4. the full pipeline: parsed rows + period filter + hybrid search + rerank + verify,
     with "not found" for a missing period and growth calculated in code
and scores each one by EXACT MATCH on the number. Close is wrong.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python financial_pdf_search.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/financial_report.txt     the full log you see in the console
        output/financial_metrics.json   every number, and every answer

The company, its segments and its numbers are made up for the demo. The "embedding" is a
small stand-in that behaves like a real one: words map to meanings, and numbers and
periods are split into small pieces that carry little weight.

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
COMPANY = "Demo Capital"
CHUNK_SIZE = 220                # naive chunking: characters per chunk
TOP_K = 10
RRF_K = 60                      # reciprocal rank fusion: score = 1 / (60 + rank)
NOT_FOUND = "NOT FOUND"


# =============================================================================
# 0. Sample dataset: text extracted from two quarterly reports, and test questions
# =============================================================================
# A layout-aware parser keeps tables as tables. Each TABLE block below is what it gives us.
# The older period is the left column, as in many reports.
SEGMENT_TABLE = """TABLE: Segment results | unit: crore
Segment | Line item | {p0} | {p1}
{rows}
Note: figures in brackets are losses."""

REPORTS = {
    "demo_capital_q1_fy25": {
        "periods": ("Q1 FY24", "Q1 FY25"), "page": 16,
        "rows": [("Broking", "Revenue", "1,045", "1,236"), ("Broking", "EBITDA", "488", "571"),
                 ("Broking", "Net profit", "362", "398"),
                 ("Mutual funds", "Revenue", "190", "228"), ("Mutual funds", "EBITDA", "70", "90"),
                 ("Mutual funds", "Net profit", "47", "61"),
                 ("Lending", "Revenue", "131", "163"), ("Lending", "EBITDA", "55", "74"),
                 ("Lending", "Net profit", "40", "53"),
                 ("New ventures", "Revenue", "10", "17"), ("New ventures", "EBITDA", "(8)", "(12)"),
                 ("New ventures", "Net profit", "(10)", "(16)")]},
    "demo_capital_q2_fy25": {
        "periods": ("Q2 FY24", "Q2 FY25"), "page": 18,
        "rows": [("Broking", "Revenue", "1,102", "1,284"), ("Broking", "EBITDA", "512", "590"),
                 ("Broking", "Net profit", "385", "412"),
                 ("Mutual funds", "Revenue", "201", "246"), ("Mutual funds", "EBITDA", "78", "96"),
                 ("Mutual funds", "Net profit", "52", "66"),
                 ("Lending", "Revenue", "140", "171"), ("Lending", "EBITDA", "61", "79"),
                 ("Lending", "Net profit", "44", "57"),
                 ("New ventures", "Revenue", "12", "19"), ("New ventures", "EBITDA", "(9)", "(14)"),
                 ("New ventures", "Net profit", "(11)", "(18)")]},
}

LETTER = ("Letter to shareholders. This quarter our broking business kept growing, and revenue and profit "
          "rose in every segment except new ventures. We continue to invest in lending and mutual funds, "
          "and we expect profit growth to continue across the business.")

# (question, exact expected answer). Values are in crore; growth is a percentage.
QUESTIONS = [
    ("What was the net profit of the broking segment in Q2 FY25?", "412 crore, page 18"),
    ("What was broking revenue in Q2 FY25?", "1,284 crore, page 18"),
    ("What was the EBITDA of the mutual funds segment in Q2 FY25?", "96 crore, page 18"),
    ("What was the net profit of new ventures in Q2 FY25?", "-18 crore, page 18"),
    ("What was the PAT of the lending segment in Q2 FY25?", "57 crore, page 18"),
    ("How much did the broking business earn in Q2 FY25?", "412 crore, page 18"),
    ("What was broking net profit in Q2 FY24?", "385 crore, page 18"),
    ("What was the revenue of the mutual funds segment in Q1 FY25?", "228 crore, page 16"),
    ("What was the lending EBITDA in Q1 FY25?", "74 crore, page 16"),
    ("What was broking revenue in Q3 FY25?", NOT_FOUND),
    ("What was the year-on-year growth in broking net profit in Q2 FY25?", "7.0%"),
]


def report_text(name: str) -> str:
    r = REPORTS[name]
    q = r["periods"][1].split()[0]
    rows = "\n".join(" | ".join(row) for row in r["rows"])
    return (f"--- page 3 ---\n{COMPANY} {q} FY25 results. {LETTER}\n"
            f"--- page {r['page']} ---\n" + SEGMENT_TABLE.format(p0=r["periods"][0], p1=r["periods"][1], rows=rows))


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the extracted report text and the test questions, if they aren't there yet."""
    if folder.exists():
        return
    (folder / "reports").mkdir(parents=True)
    for name in REPORTS:
        (folder / "reports" / f"{name}.txt").write_text(report_text(name) + "\n", encoding="utf-8")
    qs = [{"question": q, "answer": a} for q, a in QUESTIONS]
    (folder / "questions.json").write_text(json.dumps(qs, indent=2), encoding="utf-8")


def load_reports(folder: Path) -> Dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))}


def load_questions(path: Path) -> List[Tuple[str, str]]:
    return [(q["question"], q["answer"]) for q in json.loads(path.read_text(encoding="utf-8"))]


# =============================================================================
# 1. Naive: fixed-size chunks of plain extracted text
# =============================================================================
def plain_text(text: str) -> str:
    """What a basic PDF-to-text tool gives you: the table loses its shape and its header."""
    keep = [ln for ln in text.splitlines() if not ln.startswith(("---", "TABLE:", "Segment |"))]
    return " ".join(ln.replace(" | ", " ") for ln in keep)


def naive_chunks(reports: Dict[str, str], size: int = CHUNK_SIZE) -> List[dict]:
    chunks = []
    for name, text in reports.items():
        flat = plain_text(text)
        for i in range(0, len(flat), size):
            chunks.append({"name": f"{name}#{i // size}", "text": flat[i:i + size], "page": "?", "unit": "?"})
    return chunks


# =============================================================================
# 2. The table parser: every row becomes a line that carries its own labels
# =============================================================================
def to_number(cell: str) -> float:
    """'1,284' -> 1284.0 and '(18)' -> -18.0: brackets mean a loss."""
    cell = cell.strip()
    neg = cell.startswith("(") and cell.endswith(")")
    value = float(cell.strip("()").replace(",", ""))
    return -value if neg else value


def parse_table_rows(name: str, text: str) -> List[dict]:
    rows, page, unit, header = [], None, None, None
    for ln in text.splitlines():
        if ln.startswith("--- page"):
            page = int(re.findall(r"\d+", ln)[0])
        elif ln.startswith("TABLE:"):
            unit = ln.split("unit:")[1].strip()
        elif ln.startswith("Segment |"):
            header = [c.strip() for c in ln.split("|")][2:]          # the period columns
        elif header and ln.count("|") == len(header) + 1:
            seg, item, *cells = [c.strip() for c in ln.split("|")]
            for period, cell in zip(header, cells):
                quarter, fy = period.split()
                rows.append({
                    "name": f"{name}:{seg}:{item}:{period}".lower().replace(" ", "-"),
                    "text": f"{COMPANY}, {seg} segment, {item}, {period}: {cell} {unit} (page {page})",
                    "company": COMPANY, "segment": seg, "item": item, "quarter": quarter, "fy": fy,
                    "value": to_number(cell), "cell": cell, "unit": unit, "page": page})
    return rows


# =============================================================================
# 3. Vector search: the stand-in embedding (meaning, not exact values)
# =============================================================================
MEANING = {
    "revenue": "revenue", "income": "revenue", "sales": "revenue",
    "profit": "profit", "earn": "profit", "earned": "profit", "earnings": "profit",
    "ebitda": "ebitda", "operating": "ebitda",
    "broking": "broking", "brokerage": "broking", "mutual": "funds", "funds": "funds",
    "lending": "lending", "loans": "lending", "ventures": "ventures", "new": "ventures",
    "segment": "segment", "business": "segment", "growth": "growth", "growing": "growth", "rose": "growth",
}
PIECE_WEIGHT = 0.15             # numbers and periods carry almost no meaning


def embed_tokens(text: str) -> List[Tuple[str, float]]:
    out = []
    for tok in re.findall(r"[a-z]+|\d+", text.lower().replace(",", "")):
        if tok.isdigit():                              # "FY25" and "412" become small pieces
            out += [("#" + tok[i:i + 2], PIECE_WEIGHT) for i in range(0, len(tok), 2)]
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
# 4. Keyword search: BM25 that keeps periods and line items as exact tokens
# =============================================================================
STOP = set("a an the and or of to is are be it in was what how much did does for by our we this that".split())
TOKEN = re.compile(r"q[1-4]|fy\d{2}|[a-z]+|\d[\d,]*")


def keyword_tokens(text: str) -> List[str]:
    """'Q2 FY25' stays 'q2', 'fy25': the period is an exact token, not a blur."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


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


def rrf(*ranked_lists: List[Tuple[str, float]], k: int = RRF_K) -> List[Tuple[str, float]]:
    """Each document scores 1 / (60 + rank) in each list, and the scores are added."""
    score: Dict[str, float] = Counter()
    for ranked in ranked_lists:
        for rank, (name, _) in enumerate(ranked, start=1):
            score[name] += 1.0 / (k + rank)
    return sorted(score.items(), key=lambda s: -s[1])


# =============================================================================
# 5. Reading the question: period, short forms, what is asked
# =============================================================================
SHORT_FORMS = {r"\bpat\b": "net profit", r"\bprofit after tax\b": "net profit", r"\bearn\b": "net profit",
               r"\btopline\b": "revenue", r"\bmf\b": "mutual funds"}
PERIOD = re.compile(r"\bQ([1-4])\s*FY\s?(\d{2})\b", re.I)
SEGMENTS = ["Broking", "Mutual funds", "Lending", "New ventures"]
ITEMS = ["Revenue", "EBITDA", "Net profit"]


def expand_short_forms(question: str) -> str:
    """'PAT' -> 'net profit', so keyword search finds the line item either way."""
    q = question.lower()
    for pattern, full in SHORT_FORMS.items():
        q = re.sub(pattern, full, q)
    return q


def read_period(question: str) -> Optional[Tuple[str, str]]:
    m = PERIOD.search(question)
    return (f"Q{m.group(1)}", f"FY{m.group(2)}") if m else None


def mentioned(question: str, names: List[str]) -> Optional[str]:
    q = expand_short_forms(question)
    return next((n for n in names if n.lower() in q), None)


# =============================================================================
# 6. Answer and verify: copy the number exactly, then check it against the row
# =============================================================================
def format_value(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"


def answer_from_row(row: dict) -> str:
    return f"{format_value(row['value'])} {row['unit']}, page {row['page']}"


def verify(answer: str, row: dict) -> bool:
    """The number in the answer must be the number in the cited row. Otherwise block it."""
    m = re.search(r"(-?\(?[\d,]+(?:\.\d+)?\)?)\s*(?:crore|lakh)", answer)
    return bool(m) and to_number(m.group(1)) == row["value"]


# =============================================================================
# 7. The four methods
# =============================================================================
class Pipelines:
    def __init__(self, reports: Dict[str, str]):
        self.chunks = naive_chunks(reports)
        self.chunk_vec = VectorIndex(self.chunks)
        self.rows = [r for name, text in reports.items() for r in parse_table_rows(name, text)]
        self.by_name = {r["name"]: r for r in self.rows}
        self.row_vec = VectorIndex(self.rows)
        self.row_bm25 = BM25Index(self.rows)

    # 1. naive chunks + vector search, read like a model would read the flat text
    def naive(self, q: str) -> Tuple[str, str]:
        top = [n for n, _ in self.chunk_vec.search(q, k=3)]
        text = " ".join(c["text"] for n in top for c in self.chunks if c["name"] == n)
        seg, item = mentioned(q, SEGMENTS), mentioned(q, ITEMS)
        m = re.search(rf"{seg} {item} (\(?[\d,]+\)?)", text) if seg and item else None
        if not m:
            return NOT_FOUND, "-"
        source = next((n for n in top if m.group(0) in self._chunk(n)["text"]), top[0])
        return f"{format_value(to_number(m.group(1)))} (no unit, no page)", source   # first number: left column

    def _chunk(self, name: str) -> dict:
        return next(c for c in self.chunks if c["name"] == name)

    def _answer(self, name: Optional[str]) -> Tuple[str, str]:
        return (answer_from_row(self.by_name[name]), name) if name else (NOT_FOUND, "-")

    # 2. parsed rows + vector search
    def rows_vector(self, q: str) -> Tuple[str, str]:
        top = self.row_vec.search(q, k=1)
        return self._answer(top[0][0] if top else None)

    # 3. parsed rows + hybrid search
    def rows_hybrid(self, q: str) -> Tuple[str, str]:
        top = rrf(self.row_vec.search(q), self.row_bm25.search(q))
        return self._answer(top[0][0] if top else None)

    # 4. the full pipeline
    def find_row(self, q: str, period: Tuple[str, str]) -> Optional[dict]:
        allowed = [r for r in self.rows if (r["quarter"], r["fy"]) == period and r["company"] == COMPANY]
        if not allowed:                                      # never return the nearest quarter
            return None
        names = {r["name"] for r in allowed}
        qx = expand_short_forms(q)
        merged = [n for n, _ in rrf(self.row_vec.search(qx, k=len(self.rows)),
                                    self.row_bm25.search(qx, k=len(self.rows))) if n in names]
        return rerank(q, [self.by_name[n] for n in merged[:TOP_K]])

    def full_pipeline(self, q: str) -> Tuple[str, str]:
        period = read_period(q)
        if not period:
            return NOT_FOUND, "-"
        if "growth" in q.lower():                            # the code does the maths, not the model
            return growth_in_code(self, q, period)
        row = self.find_row(q, period)
        if not row:
            return NOT_FOUND, "-"
        answer = answer_from_row(row)
        return (answer, row["name"]) if verify(answer, row) else ("BLOCKED", row["name"])


def rerank(q: str, candidates: List[dict]) -> Optional[dict]:
    """Stand-in for a reranker that reads the question and the row together."""
    seg, item = mentioned(q, SEGMENTS), mentioned(q, ITEMS)

    def fit(r: dict) -> int:
        return (r["segment"] == seg) * 2 + (r["item"] == item) * 2
    return max(candidates, key=fit) if candidates else None


def growth_in_code(p: Pipelines, q: str, period: Tuple[str, str]) -> Tuple[str, str]:
    now = p.find_row(q.replace("growth", ""), period)
    before = p.find_row(q.replace("growth", ""), (period[0], f"FY{int(period[1][2:]) - 1}"))
    if not now or not before:
        return NOT_FOUND, "-"
    pct = (now["value"] - before["value"]) / abs(before["value"]) * 100
    return f"{pct:.1f}%", f"{now['name']} vs {before['name']}"


# =============================================================================
# 8. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


METHODS = [("Naive chunks + vector", "naive"),
           ("Rows + vector", "rows_vector"),
           ("Rows + hybrid", "rows_hybrid"),
           ("Full pipeline", "full_pipeline")]


def is_exact(got: str, want: str) -> bool:
    if want == NOT_FOUND or got in (NOT_FOUND, "BLOCKED"):
        return got == want
    if "no page" in got:                                     # no page: compare the number only
        return got.split()[0] == want.split()[0]
    return got == want


def evaluate(p: Pipelines, questions, method: str) -> List[dict]:
    rows = []
    for q, want in questions:
        got, source = getattr(p, method)(q)
        rows.append({"question": q, "want": want, "got": got, "source": source, "ok": is_exact(got, want)})
    return rows


def accuracy(rows: List[dict]) -> float:
    return sum(r["ok"] for r in rows) / len(rows)


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    reports = load_reports(DATA_DIR / "reports")
    questions = load_questions(DATA_DIR / "questions.json")
    p = Pipelines(reports)
    say(f"Reports: {len(reports)} quarterly reports of {COMPANY} (demo data). "
        f"Naive chunks: {len(p.chunks)}. Parsed table rows: {len(p.rows)}. Questions: {len(questions)}.")
    say(f"A parsed row: {p.rows[5]['text']}")
    say(f"Period read from a question: {read_period('Net profit of broking in Q2 FY25?')}")

    results = {name: evaluate(p, questions, m) for name, m in METHODS}
    for name, _ in METHODS:
        rows = results[name]
        say()
        say(f"=== {name} ===")
        for r in rows:
            mark = "OK  " if r["ok"] else "MISS"
            say(f"  {mark} {r['question']:<68} -> {r['got']:<26} wanted {r['want']}")
            if name == "Naive chunks + vector" and not r["ok"] and r["source"] != "-":
                say(f"         read from chunk {r['source']}: no column header, so the left column (last year)")
        say(f"  Exact match: {accuracy(rows):.0%}")

    say()
    say("=== Verify: the number must be in the cited row ===")
    row = p.find_row("broking net profit", ("Q2", "FY25"))
    for draft in ("Broking net profit in Q2 FY25 was 412 crore (page 18).",
                  "Broking net profit in Q2 FY25 was 385 crore (page 18)."):
        say(f"  {draft:<58} -> {'PASSED' if verify(draft, row) else 'BLOCKED'}  (row says {row['cell']} {row['unit']})")

    say()
    say("=== Report: exact match accuracy for each method ===")
    for name, _ in METHODS:
        say(f"  {name:<24} {accuracy(results[name]):>5.0%}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "financial_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    metrics = {n: {"exact_match": accuracy(results[n]), "rows": results[n]} for n, _ in METHODS}
    (OUTPUT_DIR / "financial_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'financial_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
