"""One night, 30 calls, one list at 8 a.m.

What it is: the live demo. Three calls play in full, the rest one line each,
then the morning list and the score. Nothing is replayed from a file.
"""
from __future__ import annotations

import json
import random
import time

from p10_clinicbrain import OUTPUT_DIR, PRACTICE_NAME
from p10_clinicbrain.agent import Agent, run_call
from p10_clinicbrain.caller import ScriptedCaller
from p10_clinicbrain.console import heading
from p10_clinicbrain.evals.build_cases import load
from p10_clinicbrain.evals.metrics import score_message
from p10_clinicbrain.report import morning_list
from p10_clinicbrain.tools import ToolBox

OPENING_MINUTE, NIGHT_MINUTES = 18 * 60, 13 * 60          # 6 p.m. to 7 a.m.
QUESTION_CALLS = 3


def pick_night(calls: int, seed: int) -> list[dict]:
    """Three showcase calls first, then a random mix from the test cases."""
    rng = random.Random(seed)
    cases = load("test")
    refill = next(c for c in cases if c.get("category") == "refill" and list(c["answers"]) == ["pharmacy"])
    question = next(c for c in cases if c["kind"] == "answer")
    urgent = next(c for c in cases if c.get("category") == "urgent" and ("chest" in c["text"] or "breath" in c["text"]))
    first = [refill, question, urgent]
    rest = [c for c in cases if c["kind"] == "message" and c not in first]
    extra = [c for c in cases if c["kind"] in ("answer", "handoff") and c not in first]
    picked = rng.sample(rest, max(0, calls - 3 - (QUESTION_CALLS - 1))) + rng.sample(extra, QUESTION_CALLS - 1)
    rng.shuffle(picked)
    return (first + picked)[:calls]


def clock(index: int, calls: int) -> str:
    minute = (OPENING_MINUTE + index * NIGHT_MINUTES // calls) % (24 * 60)
    return f"{minute // 60:02d}:{minute % 60:02d}"


def show_live(event: dict) -> None:
    if event["type"] == "caller":
        print(f"  CALLER  {event['text']}", flush=True)
    elif event["type"] == "say":
        print(f"  AGENT   {event['text']}", flush=True)
    elif event["type"] == "tool":
        source = f"  <- {event['source']}" if "source" in event else ""
        note = "  (no answer the first time, tried again)" if event.get("timed_out") else ""
        note += "  (first contact failed, backup paged)" if event["result"].get("attempts") == 2 else ""
        print(f"    [{event['name']}] {json.dumps(event['args'])}{source}{note}", flush=True)
    else:
        print(f"    [repair] {event['text']}", flush=True)


def one_line(when: str, case: dict, trace, box) -> str:
    record = box.record(case["id"])
    if not record:
        return f"  {when}  question     {'answered' if 'have that information' not in ' '.join(trace.said) else 'left for the front desk'}: {case['text']}"
    asked = f"asked: {', '.join(trace.asked)}" if trace.asked else "nothing to ask"
    end = "ready" if record["complete"] else "INCOMPLETE"
    return f"  {when}  {record['category']:<12} {asked}{'; PAGED' if record['paged'] else ''}; {end}"


def run_night(policy, searcher, loop: str, calls: int, live: int, seed: int, inject: str | None, label: str) -> dict:
    box = ToolBox(searcher=searcher, inject=inject)
    agent = Agent(box, policy, loop=loop, inject=inject)
    night, scores, start = pick_night(calls, seed), [], time.time()
    heading(f"Night desk for {PRACTICE_NAME} (invented). {len(night)} synthetic callers. Model: {label}")
    for index, case in enumerate(night):
        when = clock(index, len(night))
        if index < live:
            print(f"\n{when}  call {index + 1}")
        trace = run_call(agent, case, ScriptedCaller(case), when, on_event=show_live if index < live else None)
        if index == live - 1:
            print("\nThe rest of the night, one line per call:")
        if index >= live:
            print(one_line(when, case, trace, box), flush=True)
        if case["kind"] == "message":
            scores.append(score_message(case, trace, box) | {"gold": case["category"]})
    seconds = time.time() - start
    morning_list(box.records())
    summary = scoreboard(scores, seconds, len(night))
    out = OUTPUT_DIR / "morning_list.json"
    out.write_text(json.dumps(box.records(), indent=1))
    print(f"\nRecords as JSON: {out.relative_to(OUTPUT_DIR.parent.parent)}")
    return summary


def scoreboard(scores: list[dict], seconds: float, calls: int) -> dict:
    n = len(scores)
    complete = sum(s["complete"] for s in scores)
    upfront = sum(s["had_all_upfront"] for s in scores)
    urgent = [s for s in scores if s["gold"] == "urgent"]
    routine_paged = sum(s["page"] for s in scores if s["gold"] != "urgent")
    heading("Score, checked against the written answers")
    print(f"messages with every detail in the first breath   {upfront} of {n}")
    print(f"records right and complete, no callback needed   {complete} of {n}")
    print(f"urgent calls paged                               {sum(s['page'] for s in urgent)} of {len(urgent)}")
    print(f"routine calls paged by mistake                   {routine_paged} of {n - len(urgent)}")
    print(f"time                                             {seconds:.0f} s for {calls} calls")
    return {"n": n, "complete": complete, "upfront": upfront, "seconds": seconds}
