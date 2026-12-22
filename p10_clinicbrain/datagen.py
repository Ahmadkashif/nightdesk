"""Make training conversations, kept apart from the evaluation cases.

What it is: templates, slots and noise. Each example is a whole call: caller,
tool calls, tool results, follow-up questions, record.
Why it exists: there are no real recordings here and there must not be. The
price is that made-up callers are tidier than real ones, so scores on made-up
test calls are optimistic. The templates, names, pharmacies and policies here
appear in no evaluation case, and `check-leak` enforces that.
"""
from __future__ import annotations

import json
import random
import re

from p10_clinicbrain.prompts import SYSTEM, call_text
from p10_clinicbrain.schemas import FIELD_NAMES, QUESTIONS, REQUIRED_FIELDS

FIRST = "Imogen Caspar Noor Thandiwe Emeric Saoirse Ludo Anneke Rafiq Wilhelmina Joaquin Petra Dashiell Oksana Kwabena Mirela".split()
LAST = "Farrowgate Lindqvist Obuya Castellane Wexcombe Dragomir Haverstock Nakashiro Pellworth Zanetakis Brightholm Ferreyra".split()
PHARMACIES = ["Copperfield Chemist", "Willow Gate Pharmacy", "Ashgrove Drugs", "Sunnyside Apothecary", "Kestrel Rx",
              "Old Town Pharmacy", "Birchwood Drugstore", "Riverbend Pharmacy", "Union Square Drugs", "Hilltop Apothecary"]
MONTH_NAMES = ("January February March April May June July August September October November December").split()
DIGIT_WORDS = "oh one two three four five six seven eight nine".split()
NUMBER_WORDS = set(DIGIT_WORDS) | {"zero", "double", "triple"}      # spoken 555-01xx numbers always overlap
DURATIONS = ["since Saturday", "for five days", "about a week", "since the day before yesterday", "a couple of days",
             "for three months", "since this afternoon", "two weeks", "since Tuesday night", "about four days", "for a year",
             "since breakfast", "six weeks", "since the start of the month", "one week", "eight days", "since my birthday"]
MEDICINES = ["albuterol", "losartan", "pantoprazole", "fluoxetine", "simvastatin", "my water pill", "my sugar pills",
             "the nose spray", "my cholesterol tablets", "the patch", "my asthma pump", "clopidogrel", "my antidepressant"]

# {who} opener, {d} {p} {s} {c} details, {m} medicine. Details not used in the text get asked for.
TEMPLATES = {
    "refill": [
        "I am running low on {m}",
        "the druggist wants your okay on {m}",
        "I take {m} every day and there is one dose left",
        "my wife needs another round of {m}",
        "would you phone in {m}",
        "I used up {m} sooner than I planned",
        "we are nearly out of {m} for our boy",
        "the prescription for {m} expired",
    ],
    "appointment": [
        "I want to come in for a checkup",
        "I have to call off my visit on Tuesday",
        "could we shift my slot to the afternoon",
        "I'm hoping to see the doctor in the next few weeks",
        "please book my wife for her yearly exam",
        "put me down for the earliest opening",
        "do you have room for me on Thursday",
        "I need a time for my boy's shots",
        "I forgot my visit and need a new one",
        "I'd rather have a morning appointment",
        "I am trying to get a first visit",
        "swap my Monday time for any other day",
    ],
    "clinical": [
        "my elbow aches when I lift things",
        "I have a sore tongue",
        "my daughter has a tummy ache",
        "I feel bloated after meals",
        "there is a bump behind my ear",
        "my allergies are acting up",
        "my eczema flared up",
        "I feel light headed after the new tablets",
        "my hip is stiff in the morning",
        "the cut on my finger looks a little puffy",
        "my mother is off her food",
        "I have cramps in my legs at night",
        "my eyes are itchy and red",
        "the pill gives me an upset stomach",
    ],
    "billing": [
        "there is a fee on my account I don't understand",
        "I was sent two bills for one visit",
        "I want to know my balance",
        "the amount on the letter is wrong",
        "can I split what I owe into parts",
        "the bill went to my old house",
        "I paid and still got a reminder",
    ],
    "urgent": [
        "my wife fainted and hit the floor",
        "his speech is slurred and his mouth sags",
        "she took a whole box of tablets",
        "the cut is deep and blood keeps pouring",
        "my lips and tongue are puffing up after a peanut",
        "I am thinking of hurting myself",
        "my baby is limp and won't feed",
        "he is shaking all over and doesn't answer me",
        "I'm pregnant and bleeding a lot",
        "she drank bleach",
        "my toddler swallowed a magnet",
        "the sight in one eye went dark",
    ],
}
# [S18] Second round, written after the first model mislabelled refills on dev: more ways to ask for the same thing.
# `--variety 1` trains without these, so the effect of the data itself can be measured.
MORE_TEMPLATES = {
    "refill": [
        "could {m} be sent to a different store this time",
        "I spilled {m} and need replacements",
        "{m}, thirty days, same as before",
        "my uncle has no more {m} at home",
        "I lost {m} on the bus",
        "{m} got left at a hotel",
        "he takes {m} and it's gone",
        "can the doctor sign off on {m} again",
        "my inhaled steroid canister clicks empty, same again for {m}",
        "{m} costs less in ninety day packs, can you write it that way",
        "the dog chewed the box of {m}",
        "keep {m} going for me",
        "we threw out {m} by accident",
        "authorize {m} for another season",
        "somebody has to approve {m} before they hand it over",
        "my roommate's {m} is all gone, he asked me to phone",
        "{m} again, usual dose",
        "{m} was recalled, I need a new batch",
    ],
    "appointment": [
        "is the doctor free at lunchtime",
        "I was told to come back in six weeks",
        "take me off the schedule for today",
        "I can't get there by eleven",
        "what's the first open time",
        "my husband needs to be seen for his yearly labs",
        "I'm calling to confirm my time",
        "I need shots for a trip abroad",
        "my kid needs a camp physical",
        "can we do it by video and not in person",
        "push it to the week after",
        "I want the same doctor as last time",
        "does the doctor have a gap on the calendar",
        "my boss changed my shift so noon won't work",
        "put my twins in one after the other",
        "can grandma be seen at the same time as me",
        "I need forty minutes with the doctor, no hurry",
        "the snow means I will be staying home, find me another day",
        "I'd like a yearly hearing test",
        "get me on the calendar for a skin check",
        "I double booked myself",
        "is it possible to be seen on a Saturday",
        "which mornings are free in April",
        "my camp needs a doctor to look me over and sign",
    ],
    "clinical": [
        "I noticed a sore that won't heal",
        "my grandmother seems forgetful lately",
        "I hurt my wrist playing tennis",
        "my numbers at home are higher than usual",
        "my son pulls at his ear",
        "a spot on my back looks different",
        "I'm more tired than I should be",
        "the stitches itch",
        "I have questions about how the drug makes me feel",
        "she has loose stools",
        "my shoulder clicks and aches",
        "there is wax stuck in my ear",
        "my scalp is flaky",
        "I get a cramp in my foot when I swim",
        "my gums are tender",
        "my thumb nail turned yellow",
        "the bandage fell off, do I come back",
        "my husband snores and gasps a bit",
        "my appetite is gone",
        "I feel anxious before work",
        "there is a blister on my heel",
        "my jaw pops when I chew",
        "she keeps scratching at her elbows",
        "my voice has been hoarse",
        "my eyelid twitches",
        "he is wetting the bed again",
        "my cold sore came back",
    ],
    "billing": [
        "a collector phoned me about your office",
        "you have my old insurance on file",
        "what is this charge for",
        "the claim was turned down",
        "send me a new statement",
        "I need proof of payment",
        "I almost fainted when I saw the bill",
        "the deductible was applied wrong",
        "please explain line three of the summary you mailed",
        "my husband and I are on separate accounts now",
        "can the desk waive this late charge",
        "I have a question on my account",
        "your office has my policy number wrong",
        "I would like a price before I agree to the test",
        "the amount went up since last month",
        "is there a discount for paying in cash",
        "my flexible spending card was refused",
        "the payment went through under the wrong name",
    ],
    "urgent": [
        "there is a heavy weight on my chest",
        "his words make no sense all of a sudden",
        "I took my pills twice and now I feel very strange",
        "he hit his head hard and is confused",
        "my right arm just stopped working",
        "she cut herself on purpose",
        "his belly is rigid and he is screaming",
        "he drank antifreeze",
        "she fell and can't move",
        "he hasn't passed any water all day and he's very hot",
        "he was pulled out of the pool and is coughing and grey",
        "the cut went to the bone",
        "she got an electric shock and is confused",
        "my husband is talking nonsense and one eyelid hangs",
        "my mother choked and she still can't talk",
        "he ate mushrooms from the yard and is seeing things",
        "I was in a car crash and my neck hurts badly",
        "there is a knife wound in his leg",
        "she is having crushing pressure and pain down the arm",
        "my grandson burned half his arm with boiling oil",
        "I have a plan to end it tonight",
        "he is cold and grey and barely answers",
        "my airway feels tight after a new pill",
        "the pain is ripping through my back and I'm soaked in sweat",
        "a snake bit my ankle",
        "she collapsed at the table",
        "carbon monoxide alarm is going and we all feel sick",
    ],
}
SUMMARY = {"refill": "Refill request: {x}.", "appointment": "Scheduling request: {x}.", "clinical": "Symptom report: {x}.",
           "billing": "Billing question: {x}.", "urgent": "Urgent: {x}."}
DETAILS = {"d": ["date of birth {v}", "born {v}", "my birthday is {v}", "DOB {v}", "{v} is the birth date"],
           "p": ["I use {v}", "send it to {v}", "the pharmacy is {v}", "{v} please", "over at {v}"],
           "s": ["it has been going on {v}", "{v}", "{v} now", "started {v}"],
           "c": ["call me at {v}", "my number is {v}", "{v} is my cell", "reach me at {v}", "phone {v}"]}
# Third round: the second model said "I don't have that information" even when the answer was in the passage.
# {t} {n} {w} are drawn at random, so the only way to be right is to copy from the passage.
FACTS = [
    ("What are your Tuesday hours?", "tuesday hours", "Hours: On Tuesday we open at {t} and leave at 7 p.m.", "We open at {t} on Tuesday."),
    ("Is anyone there on Labor Day?", "labor day hours", "Holidays: We are closed on Labor Day and reopen {w} at {t}.", "No, we are closed on Labor Day and reopen {w} at {t}."),
    ("How fast do you renew a prescription?", "renewal time", "Refills: A renewal takes {n} days. Controlled drugs need a visit.", "A renewal takes {n} days."),
    ("Who reads these messages at night?", "overnight messages", "Nights: A nurse on duty reads messages every {n} hours. Routine calls are returned after {t}.", "A nurse on duty reads messages every {n} hours."),
    ("What is the fee if I just don't show up?", "no show fee", "Cancelling: Missing a visit costs {n} dollars unless you phone a day ahead.", "Missing a visit costs {n} dollars."),
    ("How long are follow-ups?", "follow-up length", "Visits: A follow-up is {n} minutes. Procedures vary.", "A follow-up is {n} minutes."),
    ("Can I see somebody by video?", "video visits", "Video: Video visits run on {w} only, from {t}.", "Yes, video visits run on {w} from {t}."),
    ("Is my plan from work accepted?", "accepted plans", "Insurance: We accept most employer plans. Ask for a list by email.", "Yes, we accept most employer plans."),
    ("Can I split my balance into payments?", "payment plan", "Bills: Balances over {n} dollars can be paid over six months.", "Yes, balances over {n} dollars can be paid over six months."),
    ("What should I bring the first time?", "first visit documents", "New patients: Bring a photo ID and a list of your medicines. Arrive {n} minutes early.", "Bring a photo ID and a list of your medicines."),
    ("What do copies of my chart cost?", "chart copy cost", "Records: Copies cost {n} dollars and are ready in a week.", "Copies cost {n} dollars."),
    ("When can I get blood drawn?", "blood draw times", "Lab: Blood is drawn from {t} on {w}. No food for eight hours before.", "Blood is drawn from {t} on {w}."),
    ("Which bus stops near you?", "bus route", "Getting here: Bus {n} stops at the front door.", "Bus {n} stops at the front door."),
    ("I need a new login code for the site", "portal login code", "Portal: Press Resend Code on the sign-in page. Codes last {n} minutes.", "Press Resend Code on the sign-in page."),
    ("How many days until test results show up?", "test results time", "Results: Most tests come back in {n} days. The doctor phones if something is wrong.", "Most tests come back in {n} days."),
    ("Is there a ramp for a wheelchair?", "wheelchair ramp", "Building: The ramp is by the side door. Ring the bell for help.", "Yes, there is a ramp."),
]
NOT_THERE = ["Do you sell vitamins?", "Is there a vending machine?", "Do you do acupuncture?", "Can you board my dog?", "Do you rent wheelchairs?",
             "Are you hiring?", "What does surgery cost at the hospital?", "Do you do eye exams?", "Do you have an office in the city?"]
CODES = {"d": "date_of_birth", "p": "pharmacy", "s": "symptom_duration", "c": "callback_number"}
OPENERS = ["Hi, this is {n}.", "Hello.", "{n} speaking.", "Hey,", "Good evening, my name is {n}.", "", "", "Um, hi.", "Sorry to call so late."]
CLOSERS = ["", "", "", "Thanks.", "Bye now.", "Please call back.", "Okay, that's it."]
REPLIES = ["{v}", "{v}.", "Sure, {v}.", "Right, that's {v}.", "Let me see. {v}.", "Yes, {v}."]
CANT = ["I don't know it.", "I can't remember, sorry.", "I'd have to look that up."]
# Policies of OTHER invented offices. The agent must read passages, not memorize this practice's facts.
POLICIES = [
    ("When do you shut on Thursdays?", "thursday closing time", ["Hours: On Thursday the office closes at 6 p.m.", "Parking: Use the lot on Birch Road."], "We close at 6 p.m. on Thursday."),
    ("Do you take walk-ins?", "walk-in visits", ["Visits: Walk-ins are seen from 9 a.m. to 11 a.m."], "Yes, walk-ins are seen from 9 a.m. to 11 a.m."),
    ("What does a late cancellation cost?", "late cancellation fee", ["Cancelling: A late cancellation costs 25 dollars.", "Bills: Pay by card or check."], "A late cancellation costs 25 dollars."),
    ("Where can I park?", "parking", ["Parking: Patients park in the garage on Elm Street."], "You can park in the garage on Elm Street."),
    ("How do I get my chart sent to another doctor?", "transfer medical records", ["Records: Sign a release form and we send records in five days."], "Sign a release form and we send records in five days."),
    ("Are you open on Christmas Eve?", "holiday hours", ["Holidays: On December 24 we close at noon."], "Yes, but we close at noon on December 24."),
    ("Do you accept Tricare?", "insurance tricare", ["Insurance: We accept Tricare and Medicare."], "Yes, we accept Tricare."),
    ("How long is a first visit?", "first visit length", ["New patients: The first visit is 60 minutes."], "The first visit is 60 minutes."),
    ("Can babies be seen at your office?", "infant patients", ["New patients: We see patients aged 12 and older."], "No, we see patients aged 12 and older."),
    ("How do I sign up for the website?", "portal sign up", ["Portal: Ask the desk for a sign-up code."], "Ask the front desk for a sign-up code."),
    ("When will I hear about my x-ray?", "x-ray results time", ["Results: X-ray results take four days."], "X-ray results take four days."),
    ("Is there an elevator?", "elevator access", ["Building: The elevator is by the back door."], "Yes, the elevator is by the back door."),
    ("Do you fix teeth?", "dental care", None, None), ("Can I rent crutches?", "crutches rental", None, None),
    ("Who is the owner of the clinic?", "clinic owner", None, None), ("Do you give massages?", "massage", None, None),
    ("What's the weather tomorrow?", "weather", None, None), ("Can I get a passport photo there?", "passport photo", None, None),
]


NOT_IN_PASSAGES = "I don't have that information."


def random_dob(rng: random.Random) -> str:
    year, month, day = rng.randint(1935, 2023), rng.randint(1, 12), rng.randint(1, 28)
    name = MONTH_NAMES[month - 1]
    return rng.choice([f"{name} {day} {year}", f"{name} {day}, {year}", f"{month}/{day}/{year}", f"{month}/{day}/{year % 100:02d}",
                       f"{day} {name} {year}", f"{month}-{day}-{year}", f"the {day}th of {name} {year}" if 3 < day < 21 else f"{name} {day} {year}"])


def random_phone(rng: random.Random) -> str:
    line = f"01{rng.randint(0, 99):02d}"
    spoken = "five five five " + " ".join(DIGIT_WORDS[int(d)] for d in line)
    return rng.choice([f"555-{line}", f"555-{line}", f"555 {line}", spoken])


def _value(code: str, rng: random.Random) -> str:
    return {"d": random_dob, "c": random_phone, "p": lambda r: r.choice(PHARMACIES), "s": lambda r: r.choice(DURATIONS)}[code](rng)


def _typo(text: str, rng: random.Random) -> str:
    """Drop or swap one letter in one ordinary word."""
    words = text.split(" ")
    spots = [i for i, w in enumerate(words) if w.isalpha() and w.islower() and len(w) > 4]
    if spots:
        i = rng.choice(spots)
        k = rng.randint(1, len(words[i]) - 2)
        words[i] = words[i][:k] + words[i][k + 1:]
    return " ".join(words)


def message_call(category: str, rng: random.Random, missing_rate: float, typo_rate: float,
                 variety: int = 2) -> list[dict]:
    """One whole call. Turns the model must learn carry train=True."""
    pool = TEMPLATES[category] + (MORE_TEMPLATES[category] if variety > 1 else [])
    core = rng.choice(pool).format(m=rng.choice(MEDICINES))
    codes = [c for c, f in CODES.items() if f in REQUIRED_FIELDS[category]]
    if category == "urgent" and rng.random() < 0.3:
        codes.append("d")
    said = [c for c in codes if rng.random() > missing_rate]
    values = {c: _value(c, rng) for c in codes}
    parts = [rng.choice(DETAILS[c]).format(v=values[c]) for c in said]
    rng.shuffle(parts)
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    body = [_typo(core, rng) if rng.random() < typo_rate else core] + parts
    if rng.random() < 0.2:
        rng.shuffle(body)
    text = " ".join([rng.choice(OPENERS).format(n=name), rng.choice([". ", ", "]).join(body) + ".", rng.choice(CLOSERS)])
    text = " ".join(text.split())
    if rng.random() < 0.15 and "p" not in said:
        text = text.lower()
        values = {c: v.lower() for c, v in values.items()}
    ordered = [c for c in CODES if c in said]
    turns = [{"role": "user", "content": text},
             {"role": "assistant", "train": True, "content": call_text("classify_message", {"category": category})},
             {"role": "tool", "content": json.dumps({"category": category})}]
    if category == "urgent":
        turns += [{"role": "assistant", "train": True, "content": call_text("page_on_call", {"reason": core})},
                  {"role": "tool", "content": json.dumps({"paged": True, "contact": "on-call clinician", "attempts": 1})}]
    fields = {CODES[c]: values[c] for c in ordered}
    pending = [f for f in REQUIRED_FIELDS[category] if f not in fields]
    while True:
        turns.append({"role": "assistant", "train": True,
                      "content": call_text("check_required_fields", {"category": category, "fields": fields})})
        turns.append({"role": "tool", "content": json.dumps({"missing": pending[:1]})})
        if not pending:
            break
        field = pending.pop(0)
        value = next(v for c, v in values.items() if CODES[c] == field)
        knows = rng.random() > 0.12
        turns += [{"role": "assistant", "content": QUESTIONS[field]},
                  {"role": "user", "content": rng.choice(REPLIES).format(v=value) if knows else rng.choice(CANT)}]
        fields = {field: value} if knows else {}
    turns.append({"role": "assistant", "train": True, "content": call_text("write_record", {"summary": SUMMARY[category].format(x=core)})})
    return turns


def fact_call(rng: random.Random) -> tuple:
    """A question, and a passage whose numbers are new every time, beside an unrelated passage."""
    values = {"t": f"{rng.randint(7, 11)}{rng.choice(['', ':15', ':30', ':45'])} a.m.", "n": rng.randint(2, 95),
              "w": rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])}
    question, query, passage, answer = rng.choice(FACTS)
    other = rng.choice([f for f in FACTS if f[0] != question])[2]
    if rng.random() < 0.25:                                # near miss: passages come back, but not the answer
        question = rng.choice(NOT_THERE)
        query, answer = question.lower().strip("?"), NOT_IN_PASSAGES
    passages = [passage.format(**values), other.format(**values)]
    rng.shuffle(passages)
    return question, query, passages, answer.format(**values).replace("..", ".")


def question_call(rng: random.Random, variety: int = 2) -> list[dict]:
    question, query, passages, answer = rng.choice(POLICIES)
    if variety > 2 and rng.random() < 0.75:
        question, query, passages, answer = fact_call(rng)
    elif passages is None and rng.random() < 0.75:         # search returned something, but not the answer
        passages, answer = rng.choice([p for p in POLICIES if p[2]])[2], NOT_IN_PASSAGES
    opener = rng.choice(["", "", "Hi, ", "Quick question. "])
    turns = [{"role": "user", "content": opener + question},
             {"role": "assistant", "train": True, "content": call_text("search_kb", {"query": query})}]
    if passages:
        turns += [{"role": "tool", "content": json.dumps({"found": True, "passages": passages})},
                  {"role": "assistant", "train": True, "content": answer}]
    return turns


# The mix leans toward urgent and clinical calls, where mistakes cost most.
MIX = {"refill": 0.20, "appointment": 0.15, "clinical": 0.19, "billing": 0.13, "urgent": 0.18, "question": 0.15}


def make_dataset(n: int, seed: int, missing_rate: float = 0.3, typo_rate: float = 0.15,
                 variety: int = 2) -> list[list[dict]]:
    rng = random.Random(seed)
    kinds = [k for k, share in MIX.items() for _ in range(round(share * n))]
    rng.shuffle(kinds)
    return [question_call(rng, variety) if k == "question" else message_call(k, rng, missing_rate, typo_rate, variety) for k in kinds]


def with_system(turns: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}] + turns


def closest_in_meaning(eval_texts: list[str]) -> list[tuple[float, str, str]]:
    """Word overlap misses paraphrase. Compare sentence vectors as well, closest pair first."""
    from p10_clinicbrain.retrieval import Embedder
    embed = Embedder()
    cores = [t.replace("{m}", "my pills") for pool in (TEMPLATES, MORE_TEMPLATES) for texts in pool.values() for t in texts]
    likeness = embed(cores) @ embed(eval_texts).T
    best = likeness.argmax(1)
    return sorted(((float(likeness[i, j]), cores[i], eval_texts[j]) for i, j in enumerate(best)), reverse=True)


# [S19] If a long run of words appears in both sets, the test is no longer a test.
def shared_ngrams(train_texts: list[str], eval_texts: list[str], n: int) -> list[str]:
    def grams(texts):
        out = set()
        for text in texts:
            words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in NUMBER_WORDS]
            out |= {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
        return out
    return sorted(grams(train_texts) & grams(eval_texts))
