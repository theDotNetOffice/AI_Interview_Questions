"""
DotNet Office - AI Interview Masterclass - Episode 11
Why the Right Document Ranks 50th in RAG | Getting It Into the Top 5

An employee asks the IT helpdesk bot: "How do I get access to the shared finance drive?"
The right document exists ("Requesting access to network storage"), but the chunk with the steps
ranks around 50th, below laptop hard drives, shared calendars and the finance expense policy.
A reranker can't fix that: it only reorders the top 20 or 50 it is given.

This file fixes the search itself, one cheap step at a time, and measures every step:
  1. Plain vector search on the raw chunks
  2. + Title and section: every chunk starts with its document title and section heading
  3. + Glossary and hybrid search: the question is expanded with company words, keyword search
     and vector search are combined with reciprocal rank fusion (RRF), archived pages are left out
For every question it prints the rank of the right chunk after each step, and for every step it
reports recall at 5, recall at 50 and mean reciprocal rank (MRR).

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rank50_to_top5.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/retrieval_report.txt     the full log you see in the console
        output/retrieval_metrics.json   every question, every step, every rank

The company and its helpdesk pages are made up for the demo. The vector search is a small
stand-in for an embedding model: like a general model, it knows ordinary English words but
nothing about this company's own names. No model, no API key.

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
COMPANY = "Demo Corp"
TOP_K = 50          # how many results each search returns (what a reranker would receive)
RRF_K = 60          # the usual constant in reciprocal rank fusion
ACCESS_SECTION = "Identity and access"


# =============================================================================
# 0. Sample dataset: an IT helpdesk knowledge base, and questions asked the way employees ask
# =============================================================================
# (doc id, section, title, archived, [(heading, text), ...])
DOCS = [
    ("netstore", "Identity and access", "Requesting access to network storage", False, [
        ("Overview", "Team folders live on the central file server. Each folder has an owner and a list of "
                     "groups that may open it. Read-only and edit groups are kept separate."),
        ("Shared drives > Steps", "Raise a request in the self-service portal under Identity and Access. Pick the group "
                  "that matches the folder, for example FIN READ for read-only, and add a short reason "
                  "for the request. Your manager approves it in the portal, and the folder appears on "
                  "your laptop within one hour after approval. Sign out and sign in again if it is missing."),
        ("Removing it", "When you move team, your old group access is removed automatically after 30 days."),
    ]),
    ("vpn", "Identity and access", "Remote access with the VPN client", False, [
        ("Overview", "The VPN client connects your company laptop to internal systems and shared folders from outside the office."),
        ("Steps", "Open the VPN client, choose the region closest to you, sign in with your company "
                  "account and approve the prompt on your authenticator app."),
        ("Problems", "If the VPN client keeps disconnecting, restart the laptop and try the backup region. Shared drives can take a minute to appear."),
    ]),
    ("unlock", "Identity and access", "Account unlock and self-service password reset", False, [
        ("Overview", "After five wrong passwords your account is locked for 15 minutes, and you lose access to mail and shared folders."),
        ("Steps", "Open the self-service password page on your phone, verify with your authenticator app, "
                  "and choose a new password. The account unlocks at once."),
        ("Rules", "A new password needs 14 characters and can't match your last five passwords."),
    ]),
    ("admin", "Identity and access", "Local administrator rights on company laptops", False, [
        ("Overview", "Most employees do not have local administrator access on their laptop."),
        ("Approval", "Temporary local administrator rights are approved by your manager and the security "
                     "team, and expire after 8 hours."),
    ]),
    ("badge", "Identity and access", "Building access cards", False, [
        ("New card", "Facilities prints a new access card at reception. Bring photo ID."),
        ("Lost card", "Report a lost access card in the portal so the old card is blocked."),
    ]),
    ("guestwifi", "Identity and access", "Guest Wi-Fi access for visitors", False, [
        ("Steps", "Reception gives visitors a one-day Wi-Fi access code."),
        ("Rules", "Guest Wi-Fi access does not reach shared internal systems."),
    ]),
    ("harddrive", "Hardware", "Requesting a new hard drive for your laptop", False, [
        ("When", "Request a new hard drive when your laptop drive is full or failing. Back up first."),
        ("Steps", "To get a new hard drive, raise a hardware request. The service desk swaps the drive, "
                  "and you get access to your shared and personal files on the new drive the same day."),
        ("Old drive", "The old drive is wiped and destroyed. You can't keep it."),
    ]),
    ("periph", "Hardware", "Requesting peripherals: monitors, keyboards and docks", False, [
        ("Overview", "Each desk can have up to two monitors, a keyboard, a mouse and a dock. Shared hot desks have one monitor."),
        ("Steps", "Order a monitor or a dock in the hardware catalogue. It's delivered to your desk "
                  "within five working days."),
        ("Returns", "Return broken peripherals and external drives to the service desk on floor 2."),
    ]),
    ("usb", "Hardware", "Using USB drives safely", False, [
        ("Rules", "Only encrypted company USB drives work on company laptops. Shared USB drives are blocked."),
        ("Finance data", "Never copy finance or payroll data to a USB drive."),
    ]),
    ("encrypt", "Hardware", "Drive encryption on company laptops", False, [
        ("Overview", "Every laptop drive is encrypted. The recovery key is stored by the service desk."),
        ("Recovery", "If the laptop asks for the drive recovery key, call the service desk to get access."),
    ]),
    ("printing", "Hardware", "Printing and print queues", False, [
        ("Overview", "Each floor has a shared printer. Print jobs wait in the print queue until you tap your card."),
        ("Clearing", "If the print queue stops, open the print queue on your laptop, cancel all jobs, and "
                     "send the document again. Then restart the printer from its panel."),
        ("Toner", "Facilities replaces toner in shared printers. Report it in the portal."),
    ]),
    ("calendar", "Collaboration", "Shared calendars and room booking", False, [
        ("Overview", "Teams use shared calendars for holidays and on-call rotas. The finance team shares "
                     "its month-end calendar with all managers."),
        ("Get access", "To get access to a shared calendar, ask its owner to share it with you."),
        ("Rooms", "Book meeting rooms from your calendar. Shared rooms release after 10 minutes if nobody checks in."),
    ]),
    ("mailbox", "Collaboration", "Shared mailboxes", False, [
        ("Overview", "Shared mailboxes, like finance at the company, are read by a whole team."),
        ("Get access", "The mailbox owner can give you access to a shared mailbox in the portal."),
    ]),
    ("mobile", "Collaboration", "Mobile device enrolment", False, [
        ("Overview", "Company mail and chat on a personal phone need the device to be enrolled."),
        ("Steps", "Install the company portal app, sign in with your company account and accept the "
                  "enrolment. Mail and chat apps then appear on the device."),
        ("Leaving", "When you leave, company apps, data and access are removed from the device."),
    ]),
    ("cloud", "Collaboration", "Your personal cloud drive", False, [
        ("Overview", "Every employee has a personal cloud drive for their own files."),
        ("Sharing", "You can share a file from your personal drive with a colleague. Don't use it for "
                    "team or finance records: team files belong on shared team storage."),
        ("Sync", "The drive syncs to your laptop. Files you don't open stay online only."),
    ]),
    ("expense", "Finance and HR", "Finance team expense policy", False, [
        ("Overview", "The finance team approves expenses within the limits of this policy."),
        ("Limits", "Hotel up to the city limit, economy flights under six hours, meals up to the daily limit. Finance sets the limits each year."),
        ("Receipts", "Upload receipts to the expense tool within 30 days. Finance checks them every month."),
    ]),
    ("invoices", "Finance and HR", "Submitting supplier invoices to finance", False, [
        ("Steps", "Send supplier invoices to the finance mailbox with the purchase order number."),
        ("Shared folder", "Paid invoices are kept in a shared archive that only finance staff can open."),
    ]),
    ("payslip", "Finance and HR", "Payslips and tax forms", False, [
        ("Where", "Your monthly payslip is in the HR portal under Pay. Tax forms appear there each April."),
        ("Questions", "Questions about pay go to the payroll team through the HR portal, not to finance."),
    ]),
    ("leave", "Finance and HR", "Leave requests", False, [
        ("Steps", "Request leave in the HR portal. Your manager approves it, and finance sees it for payroll."),
        ("Shared calendar", "Approved leave appears on your team's shared calendar."),
    ]),
    ("software", "Hardware", "Software installation requests", False, [
        ("Steps", "Request software from the software catalogue. Licensed software needs manager approval, and finance software needs finance approval too."),
        ("Not listed", "If the software isn't listed, the security team reviews it before anyone gets access."),
    ]),
    ("phish", "Collaboration", "Reporting suspicious email", False, [
        ("Steps", "Use the report button in your mail app, or in a shared mailbox, to report a suspicious email."),
        ("Clicked", "If you clicked a link, tell the service desk at once and change your password so nobody keeps access."),
    ]),
    # Old copies that were never removed: noise in the index
    ("harddrive_2021", "Hardware", "Requesting a new hard drive (2021, archived)", True, [
        ("Steps", "Hard drive requests go to the hardware team by email. Shared drives are not covered."),
        ("Drive types", "Laptops use a 256 GB drive. Bigger drives need finance approval."),
    ]),
    ("calendar_2020", "Collaboration", "Shared calendars (2020, archived)", True, [
        ("Access", "Shared calendars are managed by each team assistant."),
    ]),
    ("expense_2022", "Finance and HR", "Expense policy (2022, archived)", True, [
        ("Limits", "Finance approves shared taxi costs and team meals."),
        ("Access", "Finance staff have access to all expense reports."),
    ]),
    ("vpn_2019", "Identity and access", "Remote access (2019, archived)", True, [
        ("Steps", "Remote access uses the old dial-in client. Ask the network team for access."),
    ]),
    ("usb_2020", "Hardware", "USB drives (2020, archived)", True, [
        ("Rules", "USB drives are allowed for finance staff with manager approval."),
    ]),
    ("netshare_2018", "Identity and access", "Mapped drives (2018, archived)", True, [
        ("Steps", "Map the shared drive letter from the login script. Ask the network team for access."),
    ]),
]

QUESTIONS = [
    # (question as employees ask it, id of the chunk that answers it)
    ("How do I get access to the shared finance drive?", "netstore-2"),
    ("How do I connect to the office network from home?", "vpn-2"),
    ("I'm locked out of my account, what do I do?", "unlock-2"),
    ("Can I get a second screen for my desk?", "periph-2"),
    ("Who approves admin rights on my laptop?", "admin-2"),
    ("How do I get work email on my phone?", "mobile-2"),
    ("The printer on my floor is stuck, how do I clear it?", "printing-2"),
    ("Where do I find my salary slip?", "payslip-1"),
]

# The company's words for what employees say. Kept by the helpdesk team, grown from real questions.
GLOSSARY = {
    "shared drive": "network storage",
    "finance drive": "network storage FIN READ",
    "team drive": "network storage",
    "from home": "remote access VPN client",
    "locked out": "account unlock password reset",
    "screen": "monitor",
    "admin rights": "local administrator rights",
    "email on my phone": "mobile device enrolment company portal",
    "printer": "print queue",
    "stuck": "print queue stops",
    "salary slip": "payslip",
}


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the knowledge base and the questions as JSON, once. Edit them to try your own."""
    folder.mkdir(exist_ok=True)
    kb = folder / "helpdesk_kb.json"
    if not kb.exists():
        chunks = []
        for doc, section, title, archived, parts in DOCS:
            for n, (heading, text) in enumerate(parts, 1):
                chunks.append({"id": f"{doc}-{n}", "doc": doc, "section": section, "title": title,
                               "heading": heading, "archived": archived, "text": text})
        kb.write_text(json.dumps({"company": COMPANY, "chunks": chunks}, indent=2), encoding="utf-8")
    qfile = folder / "questions.json"
    if not qfile.exists():
        qfile.write_text(json.dumps([{"question": q, "right_chunk": r} for q, r in QUESTIONS], indent=2),
                         encoding="utf-8")
    gfile = folder / "glossary.json"
    if not gfile.exists():
        gfile.write_text(json.dumps(GLOSSARY, indent=2), encoding="utf-8")


def load_chunks(path: Path) -> List[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["chunks"]


def load_questions(path: Path) -> List[Tuple[str, str]]:
    return [(q["question"], q["right_chunk"]) for q in json.loads(path.read_text(encoding="utf-8"))]


def load_glossary(path: Path) -> Dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


# =============================================================================
# 1. Words
# =============================================================================
STOP = set("a an the and or of to is are be it in on at for by do i i'm im my me what how does with your "
           "you this that when then from up can its all any get got who where which so if as we our "
           "after before every each".split())
CODES = re.compile(r"\b([A-Z]{2,})\s+(READ|EDIT)\b")   # group names like FIN READ, HR EDIT


def stem(w: str) -> str:
    """drives -> drive, folders -> folder. Small on purpose: it doesn't know synonyms."""
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")) else w


def words(text: str) -> List[str]:
    """Lower-case words without stop words. A group name like 'FIN READ' stays one word: 'fin_read'."""
    text = CODES.sub(lambda m: f"{m.group(1)}_{m.group(2)}", text)
    return [stem(w) for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP]


# =============================================================================
# 2. The two searches
# =============================================================================
class VectorSearch:
    """A stand-in for an embedding search: cosine similarity over weighted words. Like a general
    embedding model, it matches the words you use, not your company's words for them."""

    def __init__(self, chunks: List[dict], text_of: Callable[[dict], str]):
        self.chunks = chunks
        self.texts = [text_of(c) for c in chunks]
        df = Counter(w for t in self.texts for w in set(words(t)))
        self.idf = {w: math.log(len(chunks) / n) + 1 for w, n in df.items()}
        self.vecs = [self.embed(t) for t in self.texts]

    def embed(self, text: str) -> Dict[str, float]:
        vec = Counter()
        for w in words(text):
            vec[w] += self.idf.get(w, 0.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query: str, k: int = TOP_K) -> List[dict]:
        q = self.embed(query)
        scored = [(sum(v * q.get(w, 0.0) for w, v in vec.items()), i) for i, vec in enumerate(self.vecs)]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.chunks[i] for s, i in scored[:k]]


class KeywordSearch:
    """BM25: exact words count, rare words count most. Catches names like FIN READ exactly."""

    def __init__(self, chunks: List[dict], text_of: Callable[[dict], str], k1: float = 1.2, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(words(text_of(c))) for c in chunks]
        self.avg = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int = TOP_K) -> List[dict]:
        q = set(words(query))
        scored = []
        for i, d in enumerate(self.docs):
            length = sum(d.values())
            s = sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + self.k1 * (1 - self.b + self.b * length / self.avg))
                    for w in q if w in d)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.chunks[i] for s, i in scored[:k]]


def rrf(*ranked_lists: List[dict], k: int = RRF_K, prefer: Optional[str] = None) -> List[dict]:
    """Reciprocal rank fusion: a chunk near the top of either list rises. No score tuning needed.
    prefer: a section to nudge up a little (metadata), worth about five places near the top."""
    score: Dict[str, float] = Counter()
    by_id = {}
    for lst in ranked_lists:
        for rank, c in enumerate(lst, 1):
            score[c["id"]] += 1.0 / (k + rank)
            by_id[c["id"]] = c
    if prefer:
        for i, c in by_id.items():
            if c["section"] == prefer:
                score[i] += 0.002
    return [by_id[i] for i, _ in sorted(score.items(), key=lambda s: -s[1])]


# =============================================================================
# 3. The fixes
# =============================================================================
def raw_text(chunk: dict) -> str:
    """Step 1: the chunk exactly as it was cut from the page."""
    return chunk["text"]


def contextual_text(chunk: dict) -> str:
    """Step 2: a contextual chunk. Title and section first, so it still makes sense on its own."""
    return f"{chunk['title']} > {chunk['heading']}. {chunk['text']}"


def expand_query(question: str, glossary: Dict[str, str]) -> str:
    """Bridge the words: add the company's words for what the employee said."""
    q = question.lower()
    extra = [terms for phrase, terms in glossary.items() if phrase in q]
    return question + (" " + " ".join(extra) if extra else "")


ACCESS_WORDS = {"access", "permission", "rights", "approve", "drive", "folder", "group"}


def is_access_question(question: str) -> bool:
    return bool(set(words(question)) & {stem(w) for w in ACCESS_WORDS})


class Retriever:
    """The three steps, built once over the same knowledge base."""

    def __init__(self, chunks: List[dict], glossary: Dict[str, str]):
        self.chunks, self.glossary = chunks, glossary
        self.plain = VectorSearch(chunks, raw_text)
        self.ctx_vec = VectorSearch(chunks, contextual_text)
        live = [c for c in chunks if not c["archived"]]          # metadata: leave out archived pages
        self.live_vec = VectorSearch(live, contextual_text)
        self.live_kw = KeywordSearch(live, contextual_text)

    def step1_plain(self, q: str) -> List[dict]:
        return self.plain.search(q)

    def step2_context(self, q: str) -> List[dict]:
        return self.ctx_vec.search(q)

    def step3_hybrid(self, q: str) -> List[dict]:
        expanded = expand_query(q, self.glossary)
        boost = ACCESS_SECTION if is_access_question(q) else None   # metadata: prefer the access section
        return rrf(self.live_vec.search(expanded), self.live_kw.search(expanded), prefer=boost)[:TOP_K]

    def steps(self) -> List[Tuple[str, Callable[[str], List[dict]]]]:
        return [("1 Plain vector", self.step1_plain),
                ("2 + Title and section", self.step2_context),
                ("3 + Glossary + hybrid", self.step3_hybrid)]


def rank_of(results: List[dict], right: str) -> Optional[int]:
    return next((i + 1 for i, c in enumerate(results) if c["id"] == right), None)


def metrics(ranks: List[Optional[int]]) -> dict:
    n = len(ranks)
    return {"recall_at_5": sum(1 for r in ranks if r and r <= 5) / n,
            "recall_at_50": sum(1 for r in ranks if r and r <= 50) / n,
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3)}


# =============================================================================
# 4. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    chunks = load_chunks(DATA_DIR / "helpdesk_kb.json")
    questions = load_questions(DATA_DIR / "questions.json")
    glossary = load_glossary(DATA_DIR / "glossary.json")
    r = Retriever(chunks, glossary)
    steps = r.steps()
    say(f"Knowledge base: {len(chunks)} chunks from the {COMPANY} IT helpdesk (demo data). "
        f"Questions: {len(questions)}. Glossary: {len(glossary)} entries.")

    q, right = questions[0]
    say()
    say(f'=== Plain vector search for: "{q}" ===')
    first = r.step1_plain(q)
    for i, c in enumerate(first[:5], 1):
        say(f"  #{i:<3} {c['title']} > {c['heading']}")
    say(f"  ...  the right chunk ({right}) is #{rank_of(first, right)}")

    say()
    say("=== Rank of the right chunk after each step (lower is better) ===")
    say(f"  {'Question':<55}" + "".join(f"{name.split(' ', 1)[1]:>24}" for name, _ in steps))
    all_ranks = {name: [] for name, _ in steps}
    rows = []
    for q, right in questions:
        ranks = []
        for name, fn in steps:
            rk = rank_of(fn(q), right)
            all_ranks[name].append(rk)
            ranks.append(rk)
        rows.append({"question": q, "right_chunk": right,
                     "ranks": {name: rk for (name, _), rk in zip(steps, ranks)}})
        say(f"  {q:<55}" + "".join(f"{(str(x) if x else '>50'):>24}" for x in ranks))

    say()
    say("=== What each step changed for the finance drive question ===")
    q, right = questions[0]
    say(f"  Expanded question: {expand_query(q, glossary)}")
    c = next(c for c in chunks if c["id"] == right)
    say(f"  Raw chunk:        {raw_text(c)[:90]}...")
    say(f"  Contextual chunk: {contextual_text(c)[:90]}...")
    for name, fn in steps:
        say(f"  {name:<24} rank {rank_of(fn(q), right)}")

    say()
    say("=== Report ===")
    say(f"  {'Step':<26}{'Recall@5':>10}{'Recall@50':>11}{'MRR':>8}")
    summary = {}
    for name, _ in steps:
        m = metrics(all_ranks[name])
        summary[name] = m
        say(f"  {name:<26}{m['recall_at_5']:>10.0%}{m['recall_at_50']:>11.0%}{m['mrr']:>8.2f}")
    say("  Next: send the top 50 of step 3 to a reranker (Episode 10) to put the best five first.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "retrieval_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "retrieval_metrics.json").write_text(
        json.dumps({"summary": summary, "questions": rows}, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'retrieval_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
