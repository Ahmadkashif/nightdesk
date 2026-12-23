"""Turn the hand-written case files into dev.jsonl and test.jsonl.

What it is: a parser for the {d:...} {p:...} {s:...} {c:...} markup, plus an
invented answer for each missing field, used by the scripted caller.
Why it exists: the messages stay readable for a person, and the right answers
come from the same line, so text and label cannot drift apart.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from p10_clinicbrain import CASES_DIR, SEED
from p10_clinicbrain.schemas import REQUIRED_FIELDS

CODES = {"d": "date_of_birth", "p": "pharmacy", "s": "symptom_duration", "c": "callback_number"}
CATEGORY = {"R": "refill", "A": "appointment", "C": "clinical", "B": "billing", "U": "urgent"}
TEST_SHARE = 0.64
# Answers used ONLY in evaluation. Training has its own pools in datagen.py.
ANSWERS = {
    "date_of_birth": ["August 9 1952", "3/21/1987", "June fourteenth nineteen seventy", "10-5-2009", "the 2nd of May 1948"],
    "pharmacy": ["Fennel Street Pharmacy", "Corner Mill Drugs", "Harbor Rx", "Tamarind Pharmacy", "Lantern Pharmacy"],
    "symptom_duration": ["since Thursday", "about ten days", "for a month or so", "two days", "since last week"],
    "callback_number": ["555-0198", "five five five oh one seven one", "555 0134", "555-0165", "555-0181"],
}
PHRASES = ["{v}", "Oh, sorry. {v}.", "It's {v}.", "Um, {v}, please.", "That would be {v}."]
CANNOT = "I'm sorry, I don't have that with me."


def parse_message(line: str, index: int, rng: random.Random) -> dict:
    head, text = (part.strip() for part in line.split("|", 1))
    category = CATEGORY[head.split()[0]]
    cannot = [CODES[flag[1]] for flag in head.split()[1:]]
    truth = {CODES[c]: v for c, v in re.findall(r"\{([dpsc]):([^}]*)\}", text)}
    answers = {}
    for field in REQUIRED_FIELDS[category]:
        if field not in truth and field in cannot:
            answers[field] = CANNOT
        elif field not in truth:
            truth[field] = rng.choice(ANSWERS[field])
            answers[field] = rng.choice(PHRASES).format(v=truth[field])
    return {"id": f"m{index:03d}", "kind": "message", "text": re.sub(r"\{[dpsc]:([^}]*)\}", r"\1", text),
            "category": category, "truth": truth, "answers": answers, "cannot": cannot}


def parse_question(line: str, index: int) -> dict:
    kind, doc, facts, text = (part.strip() for part in line.split("|", 3))
    return {"id": f"q{index:03d}", "kind": kind, "text": text, "doc": doc if doc != "-" else None,
            "facts": [] if facts == "-" else facts.split("/")}


def split(cases: list[dict], key: str, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Stratified: every category and question type appears in both halves."""
    dev, test = [], []
    for group in sorted({c[key] for c in cases}):
        members = [c for c in cases if c[key] == group]
        rng.shuffle(members)
        cut = round(len(members) * TEST_SHARE)
        test += members[:cut]
        dev += members[cut:]
    return dev, test


def lines(name: str) -> list[str]:
    return [l for l in (CASES_DIR / name).read_text().splitlines() if l.strip() and not l.startswith("#")]


def core_texts() -> list[str]:
    """Messages without their dates, numbers and pharmacies, for the paraphrase check."""
    return [" ".join(re.sub(r"\{[dpsc]:[^}]*\}", "", l.split("|", 1)[1]).split()) for l in lines("messages.txt")]


def build() -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    messages = [parse_message(l, i, rng) for i, l in enumerate(lines("messages.txt"))]
    questions = [parse_question(l, i) for i, l in enumerate(lines("questions.txt"))]
    dev_m, test_m = split(messages, "category", rng)
    dev_q, test_q = split(questions, "kind", rng)
    out = {"dev": dev_m + dev_q, "test": test_m + test_q}
    for name, cases in out.items():
        cases.sort(key=lambda c: c["id"])
        (CASES_DIR / f"{name}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    return out


def load(split_name: str) -> list[dict]:
    return [json.loads(l) for l in (CASES_DIR / f"{split_name}.jsonl").read_text().splitlines()]


def digest(split_name: str) -> str:
    return hashlib.sha256((CASES_DIR / f"{split_name}.jsonl").read_bytes()).hexdigest()[:12]
