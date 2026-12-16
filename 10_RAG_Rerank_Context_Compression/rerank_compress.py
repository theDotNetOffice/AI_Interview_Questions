"""
DotNet Office - AI Interview Masterclass - Episode 10
Why More Chunks Make RAG Answers Worse | Reranking and Context Compression

A technician asks the support bot for the reset steps of the X200 router. The first search
finds the right section, but ranks it tenth. Raising top k to fifteen puts it in the context,
together with the X100 steps and five copies of the same safety warning. This file compares
three ways to build the context the model reads:
  1. top 5 from the first search
  2. top 15 from the first search (the weak fix: "just raise top k")
  3. retrieve 40, rerank, keep the few above a threshold, remove near duplicates,
     compress each chunk to the relevant sentences, and put the best chunk first
and measures each one: recall, the rank of the right chunk, answer accuracy, tokens per answer.

HOW TO RUN
  Open this file in VS Code or PyCharm and press Run. That's it.
  Or from a terminal:  python rerank_compress.py

  - Python 3.9 or newer. Standard library only: no pip install, no API key.
  - On the first run it creates a small sample dataset in ./sample_data
  - Every run writes its results to ./output:
        output/rerank_report.txt      the full log you see in the console
        output/rerank_metrics.json    every question, every method, every number

The company, the routers and the manual are made up for the demo. The first search is a small
vector search, and the reranker is a stand-in for a cross-encoder: no model, no API key.

(c) DotNet Office. All Rights Reserved. https://www.dotnetoffice.com/
"""
from __future__ import annotations

import json
import math
import re
import textwrap
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "sample_data"
OUTPUT_DIR = HERE / "output"
COMPANY = "Demo Networks"
WIDE_K = 40                 # stage one: retrieve wide
KEEP_MAX = 5                # stage two: send at most this many chunks
THRESHOLD = 0.6             # keep a chunk only if it scores at least 60% of the best one
NEAR_DUPLICATE = 0.8        # word overlap above this means "the same chunk again"
NOT_FOUND = "NOT FOUND"
MODELS = ("X100", "X200", "X300")


# =============================================================================
# 0. Sample dataset: a router manual for three similar models, and test questions
# =============================================================================
WARNING = ("Safety warning: do not unplug the router during a reset or a firmware update. "
           "Keep the router away from water and heat, and use only the power adapter in the box.")

SECTIONS = [
    # (id, model, topic, page, text)
    ("x100_reset", "X100", "reset", 8,
     "Reset procedure for the X100 router. Press and hold the Reset button on the back of the router "
     "for 10 seconds, until the power light blinks amber. Release the button and wait 2 minutes. "
     "The router restarts with the factory settings."),
    ("x300_reset", "X300", "reset", 48,
     "Reset procedure for the X300 router. Hold the Reset button on the side of the router for 5 seconds. "
     "The ring light turns white when the reset is done, after about 90 seconds."),
    ("x200_reset", "X200", "reset", 28,
     "X200 router factory restore. If you forgot the admin password, you can restore the X200 router to its factory "
     "settings. 1. Keep the X200 switched on. 2. With a paper clip, hold the recessed pin button under "
     "the router for 15 seconds. 3. Let go when all the lights flash blue. 4. Wait 3 minutes, then "
     "connect to the Wi-Fi network X200-SETUP and sign in with the password on the label."),
    ("x100_firmware", "X100", "firmware", 9,
     "Firmware update on the X100. Download the firmware file from the support site, open the admin page "
     "at 192.168.1.1, go to System, then Firmware, choose the file and click Upload. It takes 4 minutes."),
    ("x200_firmware", "X200", "firmware", 29,
     "Firmware update on the X200. Open the Demo Networks app, tap Device, then Updates, then Install. "
     "The X200 restarts twice. It takes about 6 minutes."),
    ("x300_firmware", "X300", "firmware", 49,
     "Firmware update on the X300. The X300 updates itself every night at 3 AM. To update now, open the "
     "admin page at 192.168.50.1, go to Settings, then Update, and click Check now."),
    ("x100_lights", "X100", "lights", 10,
     "Status lights on the X100: what each light means. Solid green: connected. Blinking green: sending data. Blinking amber: "
     "no internet connection, check the cable from your modem. Solid red: hardware fault, contact support."),
    ("x200_lights", "X200", "lights", 30,
     "Status lights on the X200. Solid blue: connected. Pulsing blue: starting up. Solid amber: no internet. "
     "Flashing all blue: factory restore in progress."),
    ("x300_lights", "X300", "lights", 50,
     "Ring light on the X300. White: connected. Spinning white: updating. Orange: no internet. "
     "Red: overheating, move the router somewhere cooler."),
    ("x100_guest", "X100", "guest", 11,
     "Guest network on the X100. Open the admin page at 192.168.1.1, go to Wireless, then Guest, "
     "turn on Guest network, and set a name and a password. Guests can't see your other devices."),
    ("x200_guest", "X200", "guest", 31,
     "Guest Wi-Fi on the X200. In the Demo Networks app, tap Wi-Fi, then Guest, then Create. "
     "Choose how long it lasts: 4 hours, 1 day or always. Share it with a QR code."),
    ("x300_guest", "X300", "guest", 51,
     "Guest network on the X300. Go to Settings, then Networks, then Add guest network. "
     "You can limit guest speed to 20 Mbps."),
    ("x100_password", "X100", "password", 12,
     "Change the admin password on the X100. Open 192.168.1.1, go to System, then Admin password, "
     "enter the old and the new password, and click Save. The default password is admin."),
    ("x200_password", "X200", "password", 32,
     "Change the admin password on the X200. In the app, tap Settings, then Security, then Admin password. "
     "Use at least 12 characters."),
    ("x300_password", "X300", "password", 52,
     "Change the admin password on the X300. Open 192.168.50.1, go to Settings, then Account, then "
     "Password, enter the new password twice and click Apply. You will be signed out."),
    ("x100_specs", "X100", "specs", 13,
     "Specifications of the X100. Wi-Fi 5, maximum speed 1.2 Gbps, 4 Ethernet ports, covers up to 120 square meters."),
    ("x200_specs", "X200", "specs", 33,
     "Specifications of the X200. Wi-Fi 6, maximum Wi-Fi speed 3.0 Gbps, 4 Ethernet ports, one 2.5 Gbps port, "
     "covers up to 180 square meters."),
    ("x300_specs", "X300", "specs", 53,
     "Specifications of the X300. Wi-Fi 7, maximum speed 5.8 Gbps, 3 Ethernet ports, covers up to 250 square meters."),
    ("x100_parental", "X100", "parental", 14,
     "Parental controls on the X100. Open 192.168.1.1, go to Security, then Parental controls, turn them on, "
     "pick a device and set the hours when it can use the internet."),
    ("x200_parental", "X200", "parental", 34,
     "Parental controls on the X200. In the app, tap Family, add a profile for each child, and set a bedtime. "
     "Internet pauses at bedtime."),
    ("x300_parental", "X300", "parental", 54,
     "Parental controls on the X300 are in Settings, then Family. You can block sites by category."),
    ("x100_ports", "X100", "ports", 15,
     "Port forwarding on the X100. Open 192.168.1.1, go to Advanced, then Port forwarding, click Add, "
     "enter the device and the port numbers, and click Save."),
    ("x200_ports", "X200", "ports", 35,
     "Port forwarding on the X200. In the app, tap Advanced, then Port forwarding, choose the console or PC, "
     "and add the ports your game needs. For gaming, also turn on Game mode under Advanced."),
    ("x300_ports", "X300", "ports", 55,
     "Port forwarding on the X300. Go to Settings, then Advanced, then Port forwarding, and add a rule. "
     "UPnP is on by default."),
    # general pages that share words with many questions
    ("x100_mesh", "X100", "mesh", 16,
     "Mesh on the X100. The X100 can't be part of a mesh. Use a Wi-Fi extender instead."),
    ("x200_mesh", "X200", "mesh", 36,
     "Mesh on the X200. Add up to 3 more X200 units in the app: tap Add device, then Mesh point."),
    ("x300_mesh", "X300", "mesh", 56,
     "Mesh on the X300. Press the Pair button on both units within 2 minutes. The ring light turns white."),
    ("x100_wps", "X100", "wps", 17,
     "WPS on the X100. Press the WPS button on the front, then press WPS on your printer within 2 minutes."),
    ("x200_wps", "X200", "wps", 37,
     "WPS on the X200 is off by default. Turn it on in the app under Advanced, then WPS."),
    ("x300_wps", "X300", "wps", 57,
     "WPS on the X300 is not supported, for security reasons. Use the app or a QR code to connect devices."),
    ("faq_restart", None, "faq", 60,
     "FAQ: what is the difference between a restart and a reset of the router? A restart turns the router "
     "off and on and keeps your settings. A reset of the router erases your settings. Try a restart first."),
    ("faq_slow", None, "faq", 61,
     "FAQ: my router is slow. Restart the router, move it to a central place, and check for a firmware update. "
     "If it is still slow after a reset, contact support."),
    ("faq_forgot", None, "faq", 62,
     "FAQ: I forgot the router password. There are two passwords: the Wi-Fi password and the admin password. "
     "Both are on the label under the router. If you change the admin password, write it down."),
    ("faq_procedure", None, "faq", 63,
     "Before any reset procedure, write down your Wi-Fi name and password. After the reset procedure, the "
     "router uses the default settings again, and every device must connect again."),
    ("faq_lights", None, "faq", 64,
     "FAQ: which light means what? Every router model has its own status lights. See the lights page of your model."),
    ("faq_speed", None, "faq", 65,
     "FAQ: why is my Wi-Fi speed lower than the maximum speed on the box? The maximum Wi-Fi speed is measured "
     "in a lab, close to the router. Walls and distance lower the speed."),
    ("speed_test", None, "general", 66,
     "Speed test. In the Demo Networks app, tap Tools, then Speed test, to compare the Wi-Fi speed you really get with the maximum speed."),
    ("security_tips", None, "general", 67,
     "Security tips. Change the admin password and the Wi-Fi password when you set up the router, "
     "and don't share the admin password."),
    ("faq_default_password", None, "faq", 68,
     "FAQ: what is the default admin password? On every model it is printed on the label. "
     "Change the admin password the first time you sign in."),
    ("faq_wifi_versions", None, "faq", 69,
     "FAQ: do my devices get the maximum speed? Only devices with the same Wi-Fi version as the router "
     "get its maximum speed. Older phones and laptops are slower."),
    ("warranty", None, "general", 70,
     "Warranty. Every Demo Networks router has a 2 year warranty. Keep your receipt. A reset or a firmware "
     "update does not affect the warranty."),
    ("mounting", None, "general", 71,
     "Wall mounting. Use the two screws in the box. Keep the router at least 30 centimeters from the ceiling."),
    ("recycling", None, "general", 72,
     "Recycling. Don't throw the router away with household waste. Take it to an electronics recycling point."),
    ("support", None, "general", 73,
     "Contact support. Call 1800 000 000 from 9 AM to 9 PM, or chat in the Demo Networks app. "
     "Have the model name and the serial number ready."),
    ("glossary", None, "general", 74,
     "Glossary. SSID: the name of a Wi-Fi network. WAN: the port that goes to your modem. "
     "Firmware: the software inside the router. Factory settings: the settings the router had when new."),
]
# The manual repeats the same safety warning on many pages.
WARNING_PAGES = [8, 28, 48, 9, 29]

QUESTIONS = [
    # (question, id of the right section)
    ("What is the reset procedure for the X200 router?", "x200_reset"),
    ("How do I update the firmware on the X300?", "x300_firmware"),
    ("What does a blinking amber light mean on the X100?", "x100_lights"),
    ("How do I set up guest Wi-Fi on the X200?", "x200_guest"),
    ("How do I change the admin password on the X300?", "x300_password"),
    ("What is the maximum Wi-Fi speed of the X200?", "x200_specs"),
    ("How do I turn on parental controls on the X100?", "x100_parental"),
    ("How do I forward a port on the X200 for gaming?", "x200_ports"),
]


def make_sample_data(folder: Path = DATA_DIR) -> None:
    """Write the manual and the questions as JSON, once. Edit them to try your own."""
    folder.mkdir(exist_ok=True)
    manual = folder / "manual.json"
    if not manual.exists():
        chunks = [{"id": i, "model": m, "topic": t, "page": p, "text": x} for i, m, t, p, x in SECTIONS]
        chunks += [{"id": f"warning_p{p}", "model": None, "topic": "warning", "page": p, "text": WARNING}
                   for p in WARNING_PAGES]
        manual.write_text(json.dumps({"company": COMPANY, "chunks": chunks}, indent=2), encoding="utf-8")
    qfile = folder / "questions.json"
    if not qfile.exists():
        qfile.write_text(json.dumps([{"question": q, "right_chunk": r} for q, r in QUESTIONS], indent=2),
                         encoding="utf-8")


def load_manual(path: Path) -> List[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["chunks"]


def load_questions(path: Path) -> List[Tuple[str, str]]:
    return [(q["question"], q["right_chunk"]) for q in json.loads(path.read_text(encoding="utf-8"))]


# =============================================================================
# 1. Helpers: words, model names, tokens
# =============================================================================
STOP = set("a an the and or of to is are be it in on at for by do i my what how does with your you "
           "this that when then from up can its all any".split())
MODEL = re.compile(r"\bX(\d00)\b")


def words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


def model_of(text: str) -> Optional[str]:
    """The router model a question or a chunk talks about, if any."""
    found = {"X" + m for m in MODEL.findall(text)}
    return found.pop() if len(found) == 1 else None


def count_tokens(text: str) -> int:
    """A rough token count: words, numbers and punctuation. Good enough to compare methods."""
    return len(re.findall(r"\w+|[^\w\s]", text))


# =============================================================================
# 2. Stage one: the first search. Fast and rough: a small bag-of-words vector search
# =============================================================================
class VectorSearch:
    """Cosine similarity over word counts. Model numbers are just one weak word ('x'), so
    X100, X200 and X300 look almost the same to it, like they do to a real embedding."""

    def __init__(self, chunks: List[dict]):
        self.chunks = chunks
        df = Counter(w for c in chunks for w in set(words(c["text"])))
        self.idf = {w: math.log(len(chunks) / n) + 1 for w, n in df.items()}
        self.vecs = [self.embed(c["text"]) for c in chunks]

    def embed(self, text: str) -> Dict[str, float]:
        vec = Counter()
        for w in words(text):
            vec[w] += self.idf.get(w, 0.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query: str, k: int) -> List[dict]:
        q = self.embed(query)
        scored = [(sum(v * q.get(w, 0.0) for w, v in vec.items()), i)
                  for i, vec in enumerate(self.vecs)]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [dict(self.chunks[i], score=round(s, 3)) for s, i in scored[:k] if s > 0]


# =============================================================================
# 3. Stage two: the reranker. In production: a cross-encoder model. Here: a stand-in
#    that reads the question and the chunk TOGETHER, with no model and no API key.
# =============================================================================
SAME_MEANING = {"restore": "reset", "factory": "reset", "erase": "reset", "blinking": "blink",
                "blinks": "blink", "flash": "blink", "update": "firmware", "updates": "firmware",
                "forward": "port", "forwarding": "port", "ports": "port", "guest": "guest",
                "speed": "speed", "fastest": "speed", "kids": "parental", "family": "parental"}


def stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def meaning(text: str) -> set:
    """The reranker knows that 'restore' and 'factory settings' mean a reset, and that 'lights' is 'light'."""
    return {SAME_MEANING.get(stem(w), stem(w)) for w in words(text)} - {"x", "router"}


def rerank_score(question: str, chunk: dict) -> float:
    """How well does this chunk answer this question? Read both together."""
    q_model, c_model = model_of(question), model_of(chunk["text"])
    score = float(len(meaning(question) & meaning(chunk["text"])))
    asks_steps = re.search(r"\b(how|procedure|steps)\b", question.lower())
    if score and asks_steps and re.search(r"\b1\.|then", chunk["text"]):
        score += 0.5                             # the question asks for steps, the chunk has steps
    if q_model and c_model:                      # the detail a vector search blurs
        score *= 2.0 if q_model == c_model else 0.3
    return round(score, 2)


def rerank(question: str, candidates: List[dict]) -> List[dict]:
    scored = [dict(c, rerank=rerank_score(question, c)) for c in candidates]
    return sorted(scored, key=lambda c: -c["rerank"])


def keep_above_threshold(ranked: List[dict], k: int = KEEP_MAX,
                         threshold: float = THRESHOLD) -> List[dict]:
    """Not a fixed top k: if only two chunks are really relevant, send two."""
    if not ranked or ranked[0]["rerank"] == 0:
        return []
    best = ranked[0]["rerank"]
    return [c for c in ranked if c["rerank"] >= threshold * best][:k]


# =============================================================================
# 4. Cleanup: remove near duplicates, compress, keep the source
# =============================================================================
def overlap(a: str, b: str) -> float:
    wa, wb = set(words(a)), set(words(b))
    return len(wa & wb) / max(1, len(wa | wb))


def remove_near_duplicates(chunks: List[dict], limit: float = NEAR_DUPLICATE) -> List[dict]:
    """The same warning on five pages is one chunk, not five. Keep the best copy."""
    kept: List[dict] = []
    for c in chunks:
        if all(overlap(c["text"], k["text"]) < limit for k in kept):
            kept.append(c)
    return kept


def sentences(text: str) -> List[str]:
    """Split after a full stop, but not after a step number like '2.'"""
    return [s for s in re.split(r"(?<=[a-zA-Z)][.!?])\s+(?=[A-Z0-9])", text) if s]


def compress(question: str, chunk: dict) -> dict:
    """Keep the sentences that relate to the question, plus the first one (it names the model).
    Sentences are kept whole, so numbers, units and model names stay exact."""
    q = meaning(question)
    sents = sentences(chunk["text"])
    keep = [sents[0]] + [s for s in sents[1:] if meaning(s) & q or re.match(r"\d\.", s)]
    return dict(chunk, text=" ".join(keep), source=f"page {chunk['page']}")


def build_context(chunks: List[dict]) -> str:
    return "\n".join(f"[{c.get('source', 'page %d' % c['page'])}] {c['text']}" for c in chunks)


# =============================================================================
# 5. The three ways to build the context
# =============================================================================
def top_k(search: VectorSearch, q: str, k: int) -> List[dict]:
    return search.search(q, k)


def rerank_and_compress(search: VectorSearch, q: str) -> List[dict]:
    wide = search.search(q, WIDE_K)                      # 1. retrieve wide and cheap
    ranked = rerank(q, wide)                             # 2. read question + chunk together
    kept = keep_above_threshold(remove_near_duplicates(ranked))   # 3. few, varied, relevant
    return [compress(q, c) for c in kept]                # 4. relevant sentences, best first


def rank_of(chunks: List[dict], right: str) -> Optional[int]:
    return next((i + 1 for i, c in enumerate(chunks) if c["id"] == right), None)


# =============================================================================
# 6. A stand-in for the model that reads the context
# =============================================================================
TOPIC_WORDS = {"reset": "reset", "firmware": "firmware", "light": "lights", "guest": "guest",
               "password": "password", "speed": "specs", "parental": "parental", "port": "ports",
               "mesh": "mesh", "wps": "wps"}


def topic_of(question: str) -> Optional[str]:
    return next((TOPIC_WORDS[w] for w in meaning(question) if w in TOPIC_WORDS), None)


def read_answer(question: str, context: List[dict]) -> str:
    """Like a real model, it pays most attention to the start of the context. It answers from the
    first chunk on the right topic; it only checks the model name in the first three chunks."""
    on_topic = [c for c in context if c["topic"] == topic_of(question)]
    if not on_topic:
        return NOT_FOUND
    q_model = model_of(question)
    for c in context[:3]:
        if c in on_topic and c["model"] == q_model:
            return c["id"]
    return on_topic[0]["id"]


# =============================================================================
# 7. The demo run
# =============================================================================
class Report:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)


METHODS = [("Top 5 (first search)", lambda s, q: top_k(s, q, 5)),
           ("Top 15 (first search)", lambda s, q: top_k(s, q, 15)),
           ("Rerank + compress", rerank_and_compress)]


def evaluate(search: VectorSearch, questions, build) -> List[dict]:
    rows = []
    for q, right in questions:
        ctx = build(search, q)
        answer = read_answer(q, ctx)
        rows.append({"question": q, "right_chunk": right, "rank_in_context": rank_of(ctx, right),
                     "chunks": len(ctx), "tokens": count_tokens(build_context(ctx)),
                     "other_models": sum(1 for c in ctx if c["topic"] == topic_of(q) and c["model"] != model_of(q)),
                     "warnings": sum(1 for c in ctx if c["topic"] == "warning"),
                     "order": [c["id"] for c in ctx], "answer": answer, "correct": answer == right})
    return rows


def summary(rows: List[dict]) -> dict:
    n = len(rows)
    return {"recall": sum(r["rank_in_context"] is not None for r in rows) / n,
            "accuracy": sum(r["correct"] for r in rows) / n,
            "tokens": round(sum(r["tokens"] for r in rows) / n)}


def run_demo() -> Report:
    make_sample_data()
    say = Report()
    chunks = load_manual(DATA_DIR / "manual.json")
    questions = load_questions(DATA_DIR / "questions.json")
    search = VectorSearch(chunks)
    say(f"Manual: {len(chunks)} chunks for 3 router models of {COMPANY} (demo data). Questions: {len(questions)}.")

    say()
    say("=== Rank of the right chunk: first search (top 40) -> after reranking ===")
    for q, right in questions:
        before = rank_of(search.search(q, WIDE_K), right)
        after = rank_of(rerank(q, search.search(q, WIDE_K)), right)
        say(f"  {q:<52} {before if before else '>40':>4} -> {after if after else '-'}")

    results = {}
    for name, build in METHODS:
        rows = evaluate(search, questions, build)
        results[name] = rows
        say()
        say(f"=== {name} ===")
        for r in rows:
            mark = "OK  " if r["correct"] else "MISS"
            where = f"right chunk #{r['rank_in_context']}" if r["rank_in_context"] else "right chunk missing"
            say(f"  {mark} {r['question']:<52} {where:<19} answer: {r['answer']:<14} "
                f"{r['chunks']:>2} chunks {r['tokens']:>4} tokens")
        s = summary(rows)
        say(f"  Recall: {s['recall']:.0%}   Answer accuracy: {s['accuracy']:.0%}   Tokens per answer: {s['tokens']}")

    q, right = questions[0]
    say()
    say(f"=== The context for: {q} ===")
    for name, build in METHODS:
        ctx = build(search, q)
        order = ", ".join(c["id"] for c in ctx[:6]) + (f", ... ({len(ctx)} chunks)" if len(ctx) > 6 else "")
        n_other = sum(1 for c in ctx if c["topic"] == topic_of(q) and c["model"] != model_of(q))
        n_warn = sum(1 for c in ctx if c["topic"] == "warning")
        say(f"  {name:<22} {order}")
        say(f"  {'':<22} steps for other models: {n_other}   copies of the safety warning: {n_warn}")
    say("  Rerank + compress sends (best chunk first, with its page):")
    for line in build_context(rerank_and_compress(search, q)).splitlines():
        for part in textwrap.wrap(line, 100, initial_indent="    ", subsequent_indent="      "):
            say(part)

    say()
    say("=== Measure each stage on its own ===")
    wide = sum(rank_of(search.search(q, WIDE_K), r) is not None for q, r in questions) / len(questions)
    say(f"  Recall at 40, first search:        {wide:.0%}   (is the right chunk among the candidates?)")
    say(f"  Recall at 5, after reranking:      {summary(results['Rerank + compress'])['recall']:.0%}"
        f"   (is it in what we send?)")
    say(f"  Recall at 5, first search only:    {summary(results['Top 5 (first search)'])['recall']:.0%}")

    say()
    say("=== Report ===")
    say(f"  {'Method':<24}{'Recall':>8}{'Accuracy':>10}{'Tokens':>8}   (recall: the right chunk is in the context)")
    for name, _ in METHODS:
        s = summary(results[name])
        say(f"  {name:<24}{s['recall']:>8.0%}{s['accuracy']:>10.0%}{s['tokens']:>8}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "rerank_report.txt").write_text("\n".join(say.lines) + "\n", encoding="utf-8")
    metrics = {n: {"summary": summary(results[n]), "questions": results[n]} for n, _ in METHODS}
    (OUTPUT_DIR / "rerank_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nReport saved to {OUTPUT_DIR / 'rerank_report.txt'}")
    return say


if __name__ == "__main__":
    run_demo()
