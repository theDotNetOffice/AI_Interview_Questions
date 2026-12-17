"""
AI Interview Masterclass, Episode 12 (The DotNet Office)
Why RAG finds the right document but gives the wrong number, and how to read tables reliably.

Run it as is in VS Code or PyCharm (Python 3.8+, standard library only, no API key).
On the first run it creates a small dataset in ./sample_data:
  - the quarterly results page of a made-up bank, extracted as text (three quarter columns,
    two half-year columns, and one row where the extractor dropped a dash),
  - number questions with the exact expected answer.
Then it compares two ways of answering:
  1. Naive positional reader: finds the row by name in flattened text and takes a number by position.
  2. Grid + periods + lookup: parses the grid, checks it, stores every cell with metric, period,
     unit and page, normalises quarter-ended dates to fiscal quarters, looks the cell up in code,
     and verifies the number before answering.
The report is written to ./output/table_qa_report.txt and ./output/table_qa_results.json.

All names and numbers are made up for the demo.
"""
import json
import re
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUT_DIR = HERE / "output"

BANK = "Demo Bank Ltd"
PAGE = 4
UNIT = "₹ crore"
CURRENCY, SCALE = UNIT.split()
FY_START_MONTH = 4            # Indian financial year starts in April
AS_OF = date(2024, 11, 15)    # "today" for questions like "last quarter"
EXPECTED_CELLS = 6            # the row name plus five period columns

# The results page as a PDF-to-text tool returns it: columns separated by two or more spaces.
# The extractor dropped the first dash in the "Exceptional items" row, so that row is one cell short.
PAGE_TEXT = """Demo Bank Ltd - Standalone financial results for the quarter and half year ended 30 September 2024
(₹ in crore)
Particulars  Quarter ended  Quarter ended  Quarter ended  Half year ended  Half year ended
  30.09.2024  30.06.2024  30.09.2023  30.09.2024  30.09.2023
Interest earned  74,020  72,580  68,140  146,600  133,910
Interest expended  43,906  42,743  40,755  86,649  79,802
Net interest income (A-B)  30,114  29,837  27,385  59,951  54,108
Other income  11,480  10,668  10,708  22,148  20,416
Operating expenses  16,891  16,621  15,399  33,512  30,612
Operating profit  24,703  23,884  22,694  48,587  43,912
Provisions and contingencies  2,700  2,602  2,904  5,302  5,763
Exceptional items  380  -  380  -
Profit before tax  22,003  21,662  19,790  43,665  38,149
Tax expense  5,182  5,124  4,692  10,306  9,030
Net profit  16,821  16,538  15,098  33,359  29,119
Notes: Net interest income grew 10% year on year, helped by loan growth in retail and SME.
Other income rose on higher fee income and treasury gains. The exceptional item in Q1 FY25
is a one-time gain on the sale of an investment.
"""

QUESTIONS = [
    {"q": "What was the net interest income in Q2 FY25?", "expected": "30,114"},
    {"q": "What was net profit in Q1 FY25?", "expected": "16,538"},
    {"q": "What were operating expenses in Q2 FY24?", "expected": "15,399"},
    {"q": "What was other income in H1 FY25?", "expected": "22,148"},
    {"q": "What was the NII in H1 FY24?", "expected": "54,108"},
    {"q": "What were provisions and contingencies in Q1 FY25?", "expected": "2,602"},
    {"q": "What was interest earned in Q2 FY24?", "expected": "68,140"},
    {"q": "What was net profit last quarter?", "expected": "16,821"},
    {"q": "What were exceptional items in H1 FY25?", "expected": "NEEDS REVIEW"},
]

METRIC_ALIASES = {
    "net interest income": "Net interest income", "nii": "Net interest income",
    "net profit": "Net profit", "pat": "Net profit",
    "operating expenses": "Operating expenses", "opex": "Operating expenses",
    "operating profit": "Operating profit",
    "other income": "Other income",
    "interest earned": "Interest earned", "interest expended": "Interest expended",
    "provisions and contingencies": "Provisions and contingencies", "provisions": "Provisions and contingencies",
    "exceptional items": "Exceptional items",
    "profit before tax": "Profit before tax", "tax expense": "Tax expense",
}

NUMBER_WORDS = {"what was", "what were", "how much", "how many", "value of"}


# ----------------------------------------------------------------------------- dataset
def make_dataset() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "demo_bank_results_page4.txt").write_text(PAGE_TEXT, encoding="utf-8")
    (DATA_DIR / "questions.json").write_text(json.dumps(QUESTIONS, indent=2), encoding="utf-8")


def load_dataset() -> Tuple[str, List[dict]]:
    if not (DATA_DIR / "demo_bank_results_page4.txt").exists():
        make_dataset()
    text = (DATA_DIR / "demo_bank_results_page4.txt").read_text(encoding="utf-8")
    qs = json.loads((DATA_DIR / "questions.json").read_text(encoding="utf-8"))
    return text, qs


def canon_metric(name: str) -> str:
    name = re.sub(r"\s*\(.*?\)", "", name).strip()      # "Net interest income (A-B)" -> "Net interest income"
    return name


# ----------------------------------------------------------------------------- 1. naive reader
def flatten(text: str) -> str:
    """What many RAG pipelines index: the whole table as one long line of text."""
    return " ".join(text.split())


def naive_answer(flat: str, question: str) -> str:
    """Find the row by name, then take a number by position, like a model counting along a long line.
    It assumes the columns run Q1, Q2, Q3 and then H1, H2, and it ignores the year."""
    q = question.lower()
    metric = next((m for a, m in sorted(METRIC_ALIASES.items(), key=lambda x: -len(x[0])) if a in q), None)
    if metric is None:
        return "?"
    start = flat.find(metric)
    if start < 0:
        return "?"
    after = flat[start + len(metric):]
    after = re.sub(r"^\s*\(.*?\)", "", after)            # skip "(A-B)"
    tokens = re.findall(r"\d[\d,]*|-", after)
    m = re.search(r"\b([QH])([1-4])\b", question)
    if m is None:
        pos = 0                                           # no period given: take the first number
    else:
        pos = int(m.group(2)) - 1 + (3 if m.group(1) == "H" else 0)
    return tokens[pos] if pos < len(tokens) else "?"


# ----------------------------------------------------------------------------- 2. parse the grid
@dataclass
class Cell:
    metric: str
    period: str          # normalised, e.g. "Q2 FY25"
    header: str          # the original column header, e.g. "Quarter ended 30.09.2024"
    value: str           # exactly as printed, e.g. "30,114" or "-"
    unit: str
    page: int


def normalise_period(header: str, fy_start_month: int = FY_START_MONTH) -> str:
    """'Quarter ended 30.09.2024' -> 'Q2 FY25'; 'Half year ended 30.09.2024' -> 'H1 FY25'."""
    m = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", header)
    if not m:
        raise ValueError("no date in header: %r" % header)
    month, year = int(m.group(2)), int(m.group(3))
    fy = year + 1 if month >= fy_start_month else year
    months_in = (month - fy_start_month) % 12 + 1          # 1..12 months into the financial year
    if header.lower().startswith("half"):
        return "H%d FY%02d" % ((months_in - 1) // 6 + 1, fy % 100)
    return "Q%d FY%02d" % ((months_in - 1) // 3 + 1, fy % 100)


def parse_table(text: str, page: int = PAGE) -> Tuple[List[Cell], List[str], List[str]]:
    """Rebuild the grid from text, check the cell count of every row, and return
    (cells, flagged rows, column headers)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    i = next(k for k, ln in enumerate(lines) if ln.startswith("Particulars"))
    kinds = re.split(r"\s{2,}", lines[i].strip())[1:]                  # Quarter ended x3, Half year ended x2
    dates = re.split(r"\s{2,}", lines[i + 1].strip())                  # 5 dates
    headers = ["%s %s" % (k, d) for k, d in zip(kinds, dates)]
    periods = [normalise_period(h) for h in headers]
    cells, flagged = [], []
    for ln in lines[i + 2:]:
        parts = re.split(r"\s{2,}", ln.strip())
        if ln.startswith("Notes"):                                     # the text under the table
            break
        if len(parts) != EXPECTED_CELLS:                               # a cell went missing: don't trust the row
            flagged.append(canon_metric(parts[0]))
            continue
        metric = canon_metric(parts[0])
        for h, p, v in zip(headers, periods, parts[1:]):
            cells.append(Cell(metric, p, h, v, UNIT, page))
    return cells, flagged, headers


def to_num(v: str) -> int:
    return 0 if v == "-" else int(v.replace(",", ""))


def check_totals(cells: List[Cell], flagged: List[str]) -> List[str]:
    """Check that the parts add up to the totals in every column. Returns the problems found."""
    grid: Dict[Tuple[str, str], int] = {(c.metric, c.period): to_num(c.value) for c in cells}
    rules = [("Net interest income", [("Interest earned", 1), ("Interest expended", -1)]),
             ("Operating profit", [("Net interest income", 1), ("Other income", 1), ("Operating expenses", -1)]),
             ("Net profit", [("Profit before tax", 1), ("Tax expense", -1)])]
    problems = []
    for period in sorted({c.period for c in cells}):
        for total, parts in rules:
            if total in flagged or any(p in flagged for p, _ in parts):
                continue
            calc = sum(sign * grid[(p, period)] for p, sign in parts)
            if calc != grid[(total, period)]:
                problems.append("%s %s: parts give %d, table says %d" % (total, period, calc, grid[(total, period)]))
    return problems


# ----------------------------------------------------------------------------- 3. question -> lookup
def last_completed_quarter(today: date, fy_start_month: int = FY_START_MONTH) -> str:
    months_in = (today.month - fy_start_month) % 12           # 0..11 months into the financial year
    q = months_in // 3                                        # quarters already finished this year
    fy = today.year + 1 if today.month >= fy_start_month else today.year
    if q == 0:
        q, fy = 4, fy - 1
    return "Q%d FY%02d" % (q, fy % 100)


def parse_question(question: str, today: date = AS_OF) -> Tuple[Optional[str], Optional[str]]:
    """Turn the question into a small lookup: which metric, which period."""
    q = question.lower()
    metric = next((m for a, m in sorted(METRIC_ALIASES.items(), key=lambda x: -len(x[0])) if re.search(r"\b%s\b" % re.escape(a), q)), None)
    m = re.search(r"\b([qh][1-4])\s*fy\s*'?(\d{2})\b", q)
    if m:
        period = "%s FY%s" % (m.group(1).upper(), m.group(2))
    elif "last quarter" in q:
        period = last_completed_quarter(today)
    else:
        period = None
    return metric, period


def route(question: str) -> str:
    """Number questions go to the lookup, explanation questions go to normal text RAG."""
    q = question.lower()
    if q.startswith(("why", "how did", "explain", "what drove")):
        return "text"
    return "lookup" if any(w in q for w in NUMBER_WORDS) else "text"


def lookup(cells: List[Cell], metric: str, period: str) -> Optional[Cell]:
    return next((c for c in cells if c.metric == metric and c.period == period), None)


def write_answer(cell: Cell) -> str:
    """The only part a model would write: the sentence around the number."""
    return "%s in %s was %s%s %s (%s, page %d, column '%s')." % (
        cell.metric, cell.period, CURRENCY, cell.value, SCALE, BANK, cell.page, cell.header)


def verify(answer: str, cell: Cell) -> bool:
    """The number in the answer must match the cell exactly, with its unit and period."""
    nums = re.findall(r"\d{1,3}(?:,\d{3})+|\d+", answer.split("(")[0])
    return cell.value in nums and SCALE in answer and cell.period in answer


@dataclass
class Result:
    question: str
    expected: str
    naive: str
    smart: str
    cell_header: str
    note: str


def smart_answer(cells: List[Cell], flagged: List[str], question: str) -> Tuple[str, str, str]:
    """Returns (value or NEEDS REVIEW, column header, note)."""
    metric, period = parse_question(question)
    if metric is None or period is None:
        return "ASK", "", "metric or period unclear: ask the user"
    if metric in flagged:
        return "NEEDS REVIEW", "", "row '%s' is missing a cell: flagged, not answered" % metric
    cell = lookup(cells, metric, period)
    if cell is None:
        return "NOT FOUND", "", "no cell for %s, %s" % (metric, period)
    answer = write_answer(cell)
    if not verify(answer, cell):
        return "BLOCKED", cell.header, "answer did not match the cell"
    return cell.value, cell.header, answer


def exact_match(results: List[Result], attr: str) -> float:
    return sum(getattr(r, attr) == r.expected for r in results) / len(results)


# ----------------------------------------------------------------------------- demo
def run_demo() -> Dict[str, float]:
    text, questions = load_dataset()
    flat = flatten(text)
    cells, flagged, headers = parse_table(text)
    problems = check_totals(cells, flagged)

    print("Results page: %s, page %d, %d columns, %d cells stored." % (BANK, PAGE, len(headers), len(cells)))
    print("Columns: " + " | ".join("%s = %s" % (h, normalise_period(h)) for h in headers))
    print("Rows flagged (cell count wrong): %s" % (", ".join(flagged) or "none"))
    print("Totals check: %s" % ("all parts add up" if not problems else "; ".join(problems)))
    print()

    results = []
    for item in questions:
        q, exp = item["q"], item["expected"]
        naive = naive_answer(flat, q)
        smart, header, note = smart_answer(cells, flagged, q)
        results.append(Result(q, exp, naive, smart, header, note))
        print("Q: %s" % q)
        print("   naive reader : %-12s %s" % (naive, "right" if naive == exp else "WRONG"))
        print("   grid + lookup: %-12s %s" % (smart, "right" if smart == exp else "WRONG"))
        print("   %s" % note)
    naive_acc, smart_acc = exact_match(results, "naive"), exact_match(results, "smart")
    print()
    print("Exact match: naive reader %.0f%%, grid + periods + lookup %.0f%%" % (naive_acc * 100, smart_acc * 100))
    print("Routing: 'Why did other income rise?' -> %s, 'What was NII in Q2 FY25?' -> %s"
          % (route("Why did other income rise?"), route("What was NII in Q2 FY25?")))

    OUT_DIR.mkdir(exist_ok=True)
    lines = ["Table question answering report: %s results, page %d" % (BANK, PAGE), "",
             "%-55s %-14s %-14s %s" % ("Question", "Expected", "Naive", "Grid + lookup")]
    for r in results:
        lines.append("%-55s %-14s %-14s %s" % (r.question, r.expected, r.naive, r.smart))
    lines += ["", "Exact match accuracy",
              "  1 Naive positional reader       %3.0f%%" % (naive_acc * 100),
              "  2 Grid + periods + lookup       %3.0f%%" % (smart_acc * 100),
              "", "Flagged rows: %s" % (", ".join(flagged) or "none"),
              "Totals check: %s" % ("all parts add up" if not problems else "; ".join(problems))]
    (OUT_DIR / "table_qa_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "table_qa_results.json").write_text(json.dumps({
        "naive_exact_match": naive_acc, "smart_exact_match": smart_acc, "flagged_rows": flagged,
        "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Report saved to %s" % (OUT_DIR / "table_qa_report.txt"))
    return {"naive": naive_acc, "smart": smart_acc}


if __name__ == "__main__":
    run_demo()
