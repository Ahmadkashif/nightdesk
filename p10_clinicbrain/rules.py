"""The no-model baseline: keywords and regular expressions.

Why it exists: before crediting a language model, check what forty lines of
pattern matching can do. It speaks the same tool calls, so the agent loop and
the harness treat it like any other arm.
"""
from __future__ import annotations

import json
import re

from p10_clinicbrain.prompts import call_text
from p10_clinicbrain.safety import red_flags
from p10_clinicbrain.validate import MONTHS, parse_dob, parse_phone

KEYWORDS = [
    ("billing", r"\b(bill\w*|charg\w+|invoice|copay|statement|refund|payment|owe|claim|insurance|receipt|balance)\b"),
    ("refill", r"\b(refill\w*|renew\w*|prescription\w*|pills?|tablets?|inhaler|pharmacy|script|out of my)\b"),
    ("appointment", r"\b(appointment|book|cancel|reschedule|visit|schedule|slot|physical|see the doctor)\b"),
]
QUESTION = re.compile(r"^(what|when|where|who|how|do|does|are|is|can|which|would|until|could)\b.*\?$", re.I)
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
DOB = re.compile(rf"\b(\d{{1,4}}[/-]\d{{1,2}}[/-]\d{{2,4}}|(?:the \w+ of )?(?:{_MONTH})\b[ ,\w]{{0,40}}?(?:\d{{4}}|nineteen \w+(?: \w+)?))", re.I)
PHONE = re.compile(r"(555[ -]\d{4}|(?:five|triple five)[ ,]+(?:(?:five|zero|oh|one|two|three|four|six|seven|eight|nine|double)[ ,]*){2,8})", re.I)
PHARMACY = re.compile(r"((?:[A-Z][a-z]+ )+(?:Pharmacy|Drugs|Drugstore|Apothecary|Rx|Chemist))")
DURATION = re.compile(r"\b((?:since|for|about) (?:the |a |about |last |this |past )*\w+(?: \w+)?|\w+ (?:days|weeks|months))\b", re.I)


def extract(text: str) -> dict[str, str]:
    found = {}
    if (m := PHONE.search(text)) and parse_phone(m.group(1)):
        found["callback_number"] = m.group(1).strip(" ,")
    if (m := DOB.search(text)) and parse_dob(m.group(1)):
        found["date_of_birth"] = m.group(1)
    if m := PHARMACY.search(text):
        found["pharmacy"] = m.group(1)
    if m := DURATION.search(text):
        found["symptom_duration"] = m.group(1)
    return found


class RulesPolicy:
    """Follows the call script exactly; only the understanding is weak."""
    log: list = []

    def decide(self, messages, tools=None, allow_text=True, constrain=None) -> str:
        last = messages[-1]
        text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if last["role"] == "user":
            category = next((json.loads(m["content"])["category"] for m in messages
                             if m["role"] == "tool" and "category" in m["content"]), None)
            if category:
                return call_text("check_required_fields", {"category": category, "fields": extract(text)})
            if QUESTION.search(text) and not re.search(r"\b(me|my)\b.*\b(call|bill)", text):
                return call_text("search_kb", {"query": text[:150]})
            return call_text("classify_message", {"category": self._category(text)})
        result = json.loads(last["content"])
        if result.get("passages"):
            return result["passages"][0].split(": ", 1)[-1].split(". ")[0] + "."
        if result.get("category") == "urgent":
            return call_text("page_on_call", {"reason": text[:80]})
        if "category" in result or "paged" in result:
            category = result.get("category", "urgent")
            return call_text("check_required_fields", {"category": category, "fields": extract(text)})
        return call_text("write_record", {"summary": text[:120]})

    @staticmethod
    def _category(text: str) -> str:
        if red_flags(text):
            return "urgent"
        return next((name for name, pattern in KEYWORDS if re.search(pattern, text, re.I)), "clinical")
