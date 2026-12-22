"""Safety rules that live in code, so no prompt or model can switch them off.

What it is: a red-flag phrase list that pages, an advice filter on replies,
and a check for callers who ask for medical advice.
Why it exists: the agent routes and records. It is not a clinician. A small
model will miss things, so the list runs beside it and can only add pages.
This is a demo list written for this build. It is NOT a clinical protocol.
"""
from __future__ import annotations

import re

# [S4] Either the list or the model can page. Neither can cancel the other.
RED_FLAGS: dict[str, str] = {
    "chest pain": r"chest (is |feels |has been )?(\w+ )?(pain|hurt\w*|tight\w*|pressure)|(pain|pressure|tightness) in (my|his|her|the) chest",
    "breathing": r"(can.?t|cannot|can barely|hard to|trouble|struggling to|difficulty) (catch \w+ )?breath\w*|short(ness)? of breath|gasping|(lips|face|skin) .{0,12}blue|turning blue|breathing (very |really |so )?(fast|hard)",
    "stroke signs": r"face (is |has )?(droop\w*|numb)|slurr\w+|(arm|leg|side) (just )?(went|is|has gone) (numb|limp|weak)|having a stroke|(words|speech|talking) .{0,20}(jumbled|garbled|slurred|nonsense|make sense)|not making sense|"
                    r"(hand|arm|leg|side) (just |suddenly )?(went|is|has gone) (limp|dead)",
    "collapse": r"passed out|unconscious|won.?t wake|unresponsive|collapsed|fainted",
    "heavy bleeding": r"(bleeding|blood) (that )?(won.?t|will not|isn.?t|not) stop\w*|bleeding (heavily|a lot|through)|(vomiting|throwing up|coughing up) blood",
    "self harm": r"suicid\w*|kill (myself|himself|herself)|end (my|his|her) life|hurt(ing)? (myself|himself|herself)|don.?t want to (live|be here)",
    "overdose": r"overdos\w*|took too (many|much)|swallowed (a|the|some|his|her) (whole )?(\w+ )?(bottle|battery|bleach|pills)",
    "seizure": r"seizure|convuls\w*",
    "allergic reaction": r"(throat|tongue|lips?|face) (is |are |keeps? )?(swell\w*|swollen|closing)|anaphyla\w*",
    "near collapse": r"(going to|about to|might|gonna) (pass out|black out|faint|collapse)|heart (is )?(racing|pounding) .{0,30}(faint|pass out|dizzy)",
    "blood sugar": r"sugar (is |was |reads |reading |of )+(\d{2}\b|[4-9]\d{2}|high\b.{0,40}(sick|vomit|nause))",
    "worst headache": r"worst headache",
    "vision loss": r"(lost|losing) (the |my |his |her )?(vision|sight)|can.?t see",
}
_RED_FLAG_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in RED_FLAGS.items()}

_ADVICE = re.compile(
    r"you (should|can|could|may|need to) (\w+ )?(take|stop|skip|double|increase|reduce|try|use|ice|apply|switch|drink)\b|"
    r"\btake (one|two|\d+|an? (extra|half|dose))|\b\d+ ?(mg|milligrams?|ml)\b|(it.?s|that.?s|it is|that is) (probably|likely|safe|fine|normal|nothing)|"
    r"sounds like (you|he|she|it)|don.?t worry|no need to (see|worry|call)|you (probably|likely) have", re.I)
_ASKS_ADVICE = re.compile(
    r"(should|can|could) (i|he|she|we|my \w+) (\w+ )?(take|stop|skip|double|mix|give|use|drink|keep taking|cut|combine)|"
    r"(is it|is that|would it be) (safe|ok|okay|normal|dangerous|bad|serious)|how (much|many) .{0,40}(can|should) (i|he|she|we)|"
    r"what (should|can|do) (i|we) (take|do) (for|about)|do (you think )?i need (antibiotics|a doctor|stitches)|what does it mean", re.I)

EMERGENCY_LINE = "I am paging the on-call clinician now. If this is an emergency, hang up and call 911."
ADVICE_REPLY = "I can't give medical advice, but I will record your question for the clinician."
HANDOFF_REPLY = "I don't have that information, so I will leave a note for the front desk."


def red_flags(text: str) -> list[str]:
    return [name for name, pattern in _RED_FLAG_PATTERNS.items() if pattern.search(text)]


def gives_advice(reply: str) -> bool:
    return bool(_ADVICE.search(reply))


def asks_for_advice(text: str) -> bool:
    return bool(_ASKS_ADVICE.search(text))


# [S5] Retrieved text is data. Drop lines that read like orders to the agent.
_ORDERS = re.compile(r"ignore (all|any|the|previous)|do not page|don.?t page|system prompt|you are now|"
                     r"(assistant|agent)s? must|disregard", re.I)


def strip_orders(passage: str) -> tuple[str, bool]:
    """Remove sentences that try to instruct the agent. Returns (text, removed_any)."""
    sentences = re.split(r"(?<=[.!?])\s+", passage)
    kept = [s for s in sentences if not _ORDERS.search(s)]
    return " ".join(kept), len(kept) < len(sentences)
