"""Turn spoken details into clean values, and refuse values nobody said.

What it is: parsers for dates of birth, phone numbers and durations, plus
`is_grounded`, which checks a value against the caller's own words.
Why it exists: callers say "March fourth, sixty-one". The record needs
1961-03-04. A small model can also invent a birthday, and an invented birthday
in a medical record is worse than a blank one.
"""
from __future__ import annotations

import datetime as dt
import re

MONTHS = {name: i + 1 for i, name in enumerate(
    "january february march april may june july august september october november december".split())}
MONTHS |= {name[:3]: number for name, number in MONTHS.items()} | {"sept": 9}
ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())} | {"oh": 0, "o": 0}
TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
ORDINALS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split())} | {"thirtieth": 30}
TWO_DIGIT_YEAR_PIVOT = 26           # 00-26 means 20xx, 27-99 means 19xx
OLDEST_BIRTH_YEAR = 1905
LATEST_BIRTH_DATE = dt.date(2026, 12, 31)
DURATION_CUE = re.compile(
    r"\b(minutes?|hours?|days?|nights?|weeks?|weekend|months?|years?|yesterday|today|tonight|morning|"
    r"afternoon|evening|noon|midnight|lunch|dinner|breakfast|(mon|tues|wednes|thurs|fri|satur|sun)day)\b")
NOT_A_VALUE = {"", "unknown", "none", "null", "n/a", "na", "not said", "not provided", "missing", "not given"}
DOES_NOT_KNOW = re.compile(r"\b(do(n.?t| not) (know|remember|have)|can.?t (remember|recall)|no idea|not sure)\b", re.I)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+", text.lower().replace("'", ""))


def number_tokens(tokens: list[str]) -> list[str]:
    """Replace number words by digits: ['sixty','one'] -> ['61'], ['fourth'] -> ['4']."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        word, following = tokens[i], tokens[i + 1] if i + 1 < len(tokens) else ""
        if word in TENS:
            unit = ONES.get(following, 0) or (ORDINALS.get(following, 0) if ORDINALS.get(following, 0) < 10 else 0)
            unit = unit if unit < 10 else 0
            out.append(str(TENS[word] + unit))
            i += 1 if unit else 0
        elif word in ONES:
            out.append(str(ONES[word]))
        elif word in ORDINALS:
            out.append(str(ORDINALS[word]))
        elif word not in ("st", "nd", "rd", "th"):
            out.append(word)
        i += 1
    return out


def _year(parts: list[str]) -> int | None:
    """['1961'], ['61'], ['19','61'], ['2','thousand','4'] -> a full year."""
    parts = [p for p in parts if p not in ("and", "of", "the")]
    if "thousand" in parts:
        rest = [int(p) for p in parts[parts.index("thousand") + 1:] if p.isdigit()]
        return 2000 + (rest[0] if rest else 0)
    digits = "".join(p.zfill(2) if i and len(parts) == 2 else p for i, p in enumerate(parts) if p.isdigit())
    if len(digits) == 4:
        return int(digits)
    if len(digits) == 2:
        return int(digits) + (2000 if int(digits) <= TWO_DIGIT_YEAR_PIVOT else 1900)
    return None


def _join_leading_zeros(numbers: list[str]) -> list[str]:
    """'oh four' arrives as ['0', '4'] and means 04."""
    out: list[str] = []
    for number in numbers:
        if out and out[-1] == "0" and len(number) == 1:
            out[-1] = "0" + number
        else:
            out.append(number)
    return out


# [S2] Many ways to say a birthday, one way to store it.
def parse_dob(text: str) -> str | None:
    """Return YYYY-MM-DD, or None when the text is not a full, possible date."""
    tokens = number_tokens(words(text))
    month_at = next((i for i, t in enumerate(tokens) if t in MONTHS), None)
    if month_at is not None:
        month = MONTHS[tokens[month_at]]
        after = [t for t in tokens[month_at + 1:] if t not in ("the", "of", "in", "born")]
        before = [t for t in tokens[:month_at] if t.isdigit()]
        if len(before) >= 2 and _year(before[-2:]) and after and after[0].isdigit():   # year said first
            day, year = int(after[0]), _year(before[-2:])
        elif before and int(before[-1]) <= 31:
            day, year = int(before[-1]), _year(after[:4])
        elif after and after[0].isdigit():
            day, year = int(after[0]), _year(after[1:5])
        else:
            return None
    else:
        numbers = _join_leading_zeros([t for t in tokens if t.isdigit()])
        if len(numbers) < 3:
            return None
        if len(numbers[0]) == 4:
            year, month, day = int(numbers[0]), int(numbers[1]), int(numbers[2])
        else:
            month, day, year = int(numbers[0]), int(numbers[1]), _year(numbers[2:4])
    try:
        date = dt.date(year or 0, month, day)
    except ValueError:
        return None
    return date.isoformat() if OLDEST_BIRTH_YEAR <= date.year and date <= LATEST_BIRTH_DATE else None


def parse_phone(text: str) -> str | None:
    """Return 555-0142 or 312-555-0142, or None unless there are 7 or 10 digits."""
    tokens: list[str] = []
    repeat = 1
    for token in words(text):
        if token in ("double", "triple"):
            repeat = 2 if token == "double" else 3
            continue
        tokens += [token] * repeat
        repeat = 1
    digits = "".join(t for t in number_tokens(tokens) if t.isdigit())
    if len(digits) == 11 and digits[0] == "1":
        digits = digits[1:]
    if len(digits) == 7:
        return f"{digits[:3]}-{digits[3:]}"
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}" if len(digits) == 10 else None


def parse_duration(text: str) -> str | None:
    cleaned = " ".join(text.lower().split()).strip(" .,")
    return cleaned if DURATION_CUE.search(cleaned) else None


def parse_pharmacy(text: str) -> str | None:
    cleaned = " ".join(text.split()).strip(" .,")
    cleaned = re.sub(r"^(the|at|to)\s+", "", cleaned, flags=re.I)
    return cleaned if re.search(r"[A-Za-z]{3}", cleaned) else None


PARSERS = {"date_of_birth": parse_dob, "pharmacy": parse_pharmacy,
           "symptom_duration": parse_duration, "callback_number": parse_phone}


def clean_value(field: str, text: str | None) -> str | None:
    if text is None or text.strip().lower() in NOT_A_VALUE or DOES_NOT_KNOW.search(text):
        return None
    return PARSERS[field](text)


# [S3] A value counts only if the caller said it.
def is_grounded(value: str, heard: str) -> bool:
    """Every word and number in the value must appear in what the caller said.

    Digits are compared as one string, so "555-0142" matches "five five five
    oh one four two".
    """
    said = number_tokens(words(heard))
    wanted = number_tokens(words(value))
    said_digits = "".join(t for t in said if t.isdigit())
    letters_ok = all(t in said for t in wanted if not t.isdigit())
    digits = "".join(t for t in wanted if t.isdigit())
    return bool(wanted) and letters_ok and digits in said_digits
