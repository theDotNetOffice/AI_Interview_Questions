"""
DotNet Office - AI Interview Masterclass - Episode 6
Why RAG Chatbots Fail on Follow-Up Questions | Query Rewriting With Chat History

The language model remembers the chat. The search doesn't. A follow-up like
"Can I split it?" reaches the search with no topic in it, so it finds the wrong page.
This file compares three ways to build the search query for a follow-up:
  1. the last message only
  2. the whole chat glued together
  3. a rewrite step that turns the follow-up into a standalone question
and measures each one on a small multi-turn golden set with recall@5.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rag_followup_rewrite.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/followup_report.txt     the full log you see in the console
        output/followup_metrics.json   every number, and every rewritten question

In production the rewriter is a small, fast language model with a short prompt
(see REWRITE_PROMPT). Here it is a rule-based stand-in, so the demo runs offline.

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
TOP_K = 5
RECENT_TURNS = 3                       # how many earlier turns the rewriter looks at


# =============================================================================
# 0. Sample dataset: a demo company's HR policy pages, and short conversations
# =============================================================================
PAGES = {
    "paternity-leave": ("Paternity leave",
                        "Fathers and secondary caregivers get 15 working days of paid paternity leave. "
                        "Take it within 6 months of the birth, in one go or in up to two parts."),
    "maternity-leave": ("Maternity leave",
                        "Mothers get 26 weeks of paid maternity leave, with up to 8 weeks before the birth."),
    "adoption-leave": ("Adoption leave",
                       "Parents who adopt a child under 3 get 12 weeks of paid adoption leave as the main "
                       "caregiver, or 15 working days as the secondary caregiver."),
    "annual-leave": ("Annual leave",
                     "You get 24 days of annual leave every year. Up to 8 unused days of annual leave move "
                     "to the next year. Plan annual leave with your manager in the HR app."),
    "sick-leave": ("Sick leave",
                   "You get 12 days of paid sick leave a year. For sick leave longer than 2 days in a row, "
                   "upload a doctor's note in the HR app."),
    "bereavement-leave": ("Bereavement leave",
                          "You get 5 days of paid bereavement leave when a close family member dies."),
    "public-holidays": ("Public holidays",
                        "The office is closed on 10 public holidays a year, listed in the holiday calendar."),
    "split-shift": ("Split shift allowance",
                    "Night team members who work a split shift, with a break of more than 3 hours, can split "
                    "their day into two parts and get a split shift allowance of 400 rupees per day."),
    "overtime": ("Overtime pay",
                 "Overtime above 9 hours a day is paid at 1.5 times your hourly rate, approved by your manager."),
    "salary-advance": ("Salary advance",
                       "You can take a salary advance of up to one month's salary, taken back from your payslip over 6 months. "
                       "For a medical emergency, the salary advance can be up to two months' salary."),
    "payslip": ("Payslips",
                "Your payslip is published on the last working day of the month in the payroll portal."),
    "bonus": ("Annual bonus",
              "The annual bonus is paid with the April salary and shown on your payslip."),
    "tax-declaration": ("Tax declaration",
                        "Declare your tax-saving investments in the payroll portal by January to lower the tax "
                        "taken from your salary."),
    "learning-budget": ("Learning budget",
                        "Every employee has a learning budget of 30,000 rupees a year for courses and books. "
                        "Unused budget can carry forward for one year."),
    "laptop-refresh": ("Laptop refresh",
                       "Laptops are refreshed every 3 years. Request a new laptop in the IT portal."),
    "laptop-damage": ("Laptop damage and repair",
                      "If your laptop is damaged or stops working, report it in the IT portal. You get a "
                      "loaner laptop the same day while the IT team repairs yours."),
    "monitors-accessories": ("Monitors and accessories",
                             "You can request a second monitor, a keyboard, a mouse or a headset in the IT portal."),
    "software-requests": ("Software requests",
                          "Request new software in the IT portal. The IT team installs approved software remotely."),
    "vpn-access": ("VPN access",
                   "Use the VPN to reach internal tools from home. Reset VPN access in the IT portal."),
    "laptop-bag": ("Laptop bag and lock",
                   "Every laptop comes with a laptop bag and a cable lock. Ask the IT portal for a new laptop bag."),
    "printers": ("Printers",
                 "Add an office printer to your laptop from the IT portal. Printing is free for work documents."),
    "wifi": ("Office Wi-Fi",
             "Connect your laptop to the office Wi-Fi with your company login. Problems go to the IT portal."),
    "password-reset": ("Password reset",
                       "Reset your company password from the IT portal or from the lock screen of your laptop."),
    "phone-reimbursement": ("Phone bill reimbursement",
                            "Claim up to 1,000 rupees a month for your phone bill in the IT portal."),
    "international-travel": ("International travel",
                             "For international travel, book economy class, or business class if the flight "
                             "is longer than 8 hours. Book through the travel desk at least 3 weeks before."),
    "business-class": ("Business class approval",
                       "Business class tickets need approval from your department head before booking."),
    "travel-per-diem": ("Travel daily allowance",
                        "The daily allowance covers meals and local transport: 2,000 rupees a day in India "
                        "and 75 US dollars a day abroad."),
    "visa-support": ("Visa support",
                     "The travel desk prepares the visa invitation letter and pays the visa fee."),
    "health-insurance": ("Health insurance",
                         "Health insurance covers you, your spouse and your children for up to 5 lakh rupees. "
                         "You can add your parents to health insurance for a yearly premium of 12,000 rupees."),
    "work-from-home": ("Work from home",
                       "You can work from home up to 2 days a week, agreed with your manager."),
}

# Each turn: (user message, the bot's answer, the page that should be found, kind).
# kind: "follow-up" only makes sense with the chat before it, "new" stands on its own.
FU, NEW = "follow-up", "new"
CONVERSATIONS = [
    [("How many days of paternity leave do I get?",
      "You get 15 working days of paid paternity leave.", "paternity-leave", NEW),
     ("Can I split it?",
      "Yes, you can take paternity leave in up to two parts.", "paternity-leave", FU),
     ("And for adoption?",
      "Adoption leave is 12 weeks for the main caregiver.", "adoption-leave", FU)],
    [("When do I get a new laptop?",
      "Laptops are refreshed every 3 years through the IT portal.", "laptop-refresh", NEW),
     ("What if it breaks before that?",
      "Report it in the IT portal and you get a loaner laptop the same day.", "laptop-damage", FU),
     ("Can I also get a second monitor?",
      "Yes, request monitors and accessories in the IT portal.", "monitors-accessories", NEW),
     ("How do I add the office printer?",
      "Add the office printer to your laptop from the IT portal.", "printers", NEW),
     ("How do I connect to the office Wi-Fi?",
      "Connect your laptop to the office Wi-Fi with your company login.", "wifi", NEW),
     ("How many sick days do I have?",
      "You get 12 paid sick days a year.", "sick-leave", NEW),
     ("Do I need a certificate for that?",
      "Only for sick leave longer than 2 days in a row.", "sick-leave", FU)],
    [("What flight options do I have for international travel?",
      "You can book economy class, or business class if the flight is longer than 8 hours.",
      "international-travel", NEW),
     ("Who approves the second option?",
      "Business class needs approval from your department head.", "business-class", FU)],
    [("Can I get a salary advance?",
      "Yes, a salary advance of up to one month's salary.", "salary-advance", NEW),
     ("What about for a medical emergency?",
      "Then the salary advance can be up to two months' salary.", "salary-advance", FU),
     ("When is it taken from my payslip?",
      "It is taken from your payslip over the next 6 months.", "salary-advance", FU),
     ("Does health insurance cover my parents?",
      "You can add your parents to health insurance for a yearly premium.", "health-insurance", NEW),
     ("How much does that cost?",
      "The premium is 12,000 rupees a year.", "health-insurance", FU)],
    [("How many days of annual leave do I get?",
      "You get 24 days of annual leave every year.", "annual-leave", NEW),
     ("Can I carry them forward?",
      "Up to 8 unused days of annual leave move to the next year.", "annual-leave", FU)],
]


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the policy pages and the conversations, if they aren't there yet."""
    if folder.exists():
        return
    (folder / "policies").mkdir(parents=True)
    for page, (title, text) in PAGES.items():
        (folder / "policies" / f"{page}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
    convs = [[{"user": u, "bot": b, "page": p, "kind": k} for u, b, p, k in c] for c in CONVERSATIONS]
    (folder / "conversations.json").write_text(json.dumps(convs, indent=2), encoding="utf-8")


def load_docs(folder: Path) -> List[dict]:
    docs = []
    for p in sorted(folder.glob("*.md")):
        title, text = p.read_text(encoding="utf-8").split("\n", 1)
        docs.append({"page": p.stem, "title": title.lstrip("# ").strip(), "text": text.strip()})
    return docs


def load_conversations(path: Path) -> List[list]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [[(t["user"], t["bot"], t["page"], t["kind"]) for t in conv] for conv in raw]


# =============================================================================
# 1. The knowledge base and a simple vector search (same idea as earlier episodes)
# =============================================================================
STOP = set("a an the and or of to in on for is are be it i my me you your we our can do does how what "
           "when which who with from at by this that so if as not but up get got have has will them they "
           "much many there also before after".split())


def words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class VectorIndex:
    def __init__(self, docs: List[dict]):
        self.docs = docs
        texts = [words(d["title"] + " " + d["text"]) for d in docs]
        df = Counter(w for t in texts for w in set(t))
        self.idf = {w: math.log(len(docs) / n) + 1 for w, n in df.items()}
        self.vecs = [self.embed(" ".join(t)) for t in texts]

    def embed(self, text: str) -> Dict[str, float]:
        tf = Counter(w for w in words(text) if w in self.idf)
        vec = {w: c * self.idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[str, float]]:
        q = self.embed(query)
        scored = [(d["page"], sum(v * q.get(w, 0.0) for w, v in vec.items()))
                  for d, vec in zip(self.docs, self.vecs)]
        scored = [s for s in scored if s[1] > 0]
        return sorted(scored, key=lambda s: -s[1])[:k]


# =============================================================================
# 2. The multi-turn golden set: for each follow-up, is the right page in the top 5?
# =============================================================================
def later_messages(conversations):
    """Every message after the first one in a chat, with the turns before it."""
    for conv in conversations:
        for i in range(1, len(conv)):
            history = [(u, b) for u, b, _, _ in conv[:i]]
            user, _, page, kind = conv[i]
            yield history, user, page, kind


def evaluate(index: VectorIndex, conversations, make_query) -> List[dict]:
    rows = []
    for history, message, page, kind in later_messages(conversations):
        query = make_query(history, message)
        found = [p for p, _ in index.search(query)]       # the right page in the top 5?
        rows.append({"message": message, "query": query, "page": page, "kind": kind,
                     "top": found[0] if found else "-", "hit": page in found})
    return rows


def recall(rows: List[dict], kind: str = "") -> float:
    rows = [r for r in rows if not kind or r["kind"] == kind]
    return sum(r["hit"] for r in rows) / len(rows)


# =============================================================================
# 3. Two simple strategies: the last message only, or the whole chat glued
# =============================================================================
def last_message_only(history, message: str) -> str:
    return message


def whole_chat_glued(history, message: str) -> str:
    return " ".join(u + " " + b for u, b in history) + " " + message


# =============================================================================
# 4. The rewriter: turn a follow-up into a standalone question
# =============================================================================
REWRITE_PROMPT = """Rewrite the last message as a question someone could understand
without the chat. Keep names, numbers and IDs exactly as written.
If it already stands on its own, return it unchanged.
Chat: {history}
Last message: {message}
Standalone question:"""

TOPICS = ["paternity leave", "maternity leave", "adoption leave", "annual leave", "sick leave",
          "sick days", "salary advance", "health insurance", "business class", "economy class",
          "laptop", "international travel", "monitor", "payslip", "learning budget", "visa"]
PRONOUN = re.compile(r"\b(it|that|this|them|those)\b", re.I)
WHAT_ABOUT = re.compile(r"^(and|what about|how about)\s+(for\s+)?(.+?)\??$", re.I)
NTH_OPTION = re.compile(r"\bthe (first|second|third) (option|one)\b", re.I)


def find_topic(text: str) -> str:
    """The first known topic in a piece of text, or ''."""
    hits = [(m.start(), t) for t in TOPICS for m in re.finditer(rf"\b{t}s?\b", text.lower())]
    return min(hits)[1] if hits else ""


def recent_topic(history) -> str:
    """Newest turn first, and the bot's answer before the user's question."""
    for user, bot in reversed(history[-RECENT_TURNS:]):
        for text in (bot, user):
            if find_topic(text):
                return find_topic(text)
    return ""


def nth_option(answer: str, nth: str) -> str:
    options = re.split(r",? or |, ", answer)
    i = ["first", "second", "third"].index(nth.lower())
    return find_topic(options[i]) if i < len(options) else ""


def rewrite(history, message: str) -> str:
    """Stand-in for the small language model that follows REWRITE_PROMPT."""
    if not history:
        return message
    m = NTH_OPTION.search(message)
    if m:                                 # "the second option": look in the bot's answer
        return message.replace(m.group(0), nth_option(history[-1][1], m.group(1)))
    topic = recent_topic(history)
    m = WHAT_ABOUT.match(message.strip())
    if m and topic:                       # "And for adoption?" -> "adoption leave"
        rest = m.group(3)
        if len(rest.split()) == 1 and len(topic.split()) == 2:
            return f"What about {rest} {topic.split()[1]}?"
        return f"{topic.capitalize()} for {rest}?"
    if PRONOUN.search(message) and topic: # "it" -> "the paternity leave"
        return PRONOUN.sub(f"the {topic}", message, count=1)
    return message                        # already standalone: leave it unchanged


# =============================================================================
# 5. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


STRATEGIES = [("Last message only", last_message_only),
              ("Whole chat glued", whole_chat_glued),
              ("Rewrite, then search", rewrite)]


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    docs = load_docs(DATA_DIR / "policies")
    conversations = load_conversations(DATA_DIR / "conversations.json")
    index = VectorIndex(docs)
    results = {name: evaluate(index, conversations, fn) for name, fn in STRATEGIES}
    n_follow = sum(r["kind"] == "follow-up" for r in results["Rewrite, then search"])
    n_new = len(results["Rewrite, then search"]) - n_follow
    say(f"Knowledge base: {len(docs)} HR policy pages. Chats: {len(conversations)}, "
        f"with {n_follow} follow-ups and {n_new} new questions.")

    for name, _ in STRATEGIES[:2]:
        rows = results[name]
        say()
        say(f"=== {name} ===")
        say(f"Follow-ups: recall@{TOP_K} {recall(rows, 'follow-up'):.0%}   "
            f"New questions: recall@{TOP_K} {recall(rows, 'new'):.0%}")
        for r in rows:
            if not r["hit"]:
                say(f"  MISS  {r['message']:<40} found {r['top']:<22} wanted {r['page']}")

    say()
    say("=== Rewrite, then search ===")
    rows = results["Rewrite, then search"]
    for r in rows:
        mark = "  " if r["query"] == r["message"] else "->"
        say(f"  {r['message']:<40}{mark} {r['query']:<50} {'OK' if r['hit'] else 'MISS'}")
    say(f"Follow-ups: recall@{TOP_K} {recall(rows, 'follow-up'):.0%}   "
        f"New questions: recall@{TOP_K} {recall(rows, 'new'):.0%}   (left unchanged)")

    say()
    say("=== Report: recall@5 for each strategy ===")
    say(f"{'':<26}" + "".join(f"{n:>24}" for n, _ in STRATEGIES))
    for label, kind in (("Follow-ups", "follow-up"), ("New questions", "new"), ("All messages", "")):
        say(f"{label:<26}" + "".join(f"{recall(results[n], kind):>24.0%}" for n, _ in STRATEGIES))

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "followup_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    metrics = {n: {"follow_ups": recall(results[n], "follow-up"), "new_questions": recall(results[n], "new"),
                   "rows": results[n]} for n, _ in STRATEGIES}
    (OUTPUT_DIR / "followup_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'followup_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
