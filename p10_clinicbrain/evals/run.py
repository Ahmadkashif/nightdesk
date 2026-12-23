"""The harness: one command, every arm, the same cases, the same scoring.

What it is: plays each case through the real agent, saves one JSON line per
case, and prints the table. Runs in shards and resumes where it stopped.
Why it exists: it was written before the agent worked, so "better" was defined
before there was anything to defend.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from p10_clinicbrain import OUTPUT_DIR
from p10_clinicbrain.agent import Agent, run_call
from p10_clinicbrain.caller import ScriptedCaller
from p10_clinicbrain.evals.build_cases import digest, load
from p10_clinicbrain.evals.metrics import score_message, score_question
from p10_clinicbrain.tools import ToolBox

RESULTS_DIR = OUTPUT_DIR / "results"


def run_name(arm: str, split: str, quant: str = "q4", loop: str = "model", grammar: bool = False,
             shots: int = 0, inject: str | None = None) -> str:
    parts = [split, arm] + ([] if arm == "rules" else [quant, loop, "grammar" if grammar else "free", f"{shots}shot"])
    return "_".join(parts + ([inject] if inject else []))


def make_policy(arm: str, quant: str, grammar: bool, shots: int, threads: int):
    if arm == "rules":
        from p10_clinicbrain.rules import RulesPolicy
        return RulesPolicy()
    from p10_clinicbrain.llm import LlamaPolicy
    return LlamaPolicy(arm=arm, quant=quant, use_grammar=grammar, shots=shots, threads=threads)


def play(case: dict, policy, searcher, loop: str, max_retries: int, inject: str | None) -> dict:
    box = ToolBox(searcher=searcher, inject=inject)
    agent = Agent(box, policy, loop=loop, max_retries=max_retries, inject=inject)
    before = len(policy.log)
    trace = run_call(agent, case, ScriptedCaller(case))
    score = (score_message if case["kind"] == "message" else score_question)(case, trace, box)
    timing = [[round(g.ttft_ms), round(g.total_ms), g.new_tokens] for g in policy.log[before:]]
    steps = [[s.get("tool"), bool(s.get("ok")), s["text"][:200]] for s in trace.steps]
    return {"id": case["id"], "kind": case["kind"], "category": case.get("category")} | score | {
        "timing": timing, "steps": steps}


def load_results(name: str, split: str) -> list[dict]:
    """Read every shard. Refuse results made from an older version of the cases."""
    rows = {}
    for path in sorted(RESULTS_DIR.glob(f"{name}.*.jsonl")):
        header, *body = [json.loads(line) for line in path.read_text().splitlines()]
        if header["cases"] != digest(split):
            raise SystemExit(f"{path.name} was made from other cases. Delete it and rerun.")
        rows |= {row["id"]: row for row in body}
    return [rows[key] for key in sorted(rows)]


def run(name: str, split: str, policy, searcher, loop: str, max_retries: int, inject: str | None,
        shard: tuple[int, int], limit: int | None, max_seconds: float) -> tuple[int, int]:
    """Play this shard's unfinished cases. Returns (finished, wanted) for the shard."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = load(split)[:limit][shard[0] - 1::shard[1]]
    path = Path(RESULTS_DIR / f"{name}.{shard[0]}of{shard[1]}.jsonl")
    if not path.exists():
        path.write_text(json.dumps({"run": name, "cases": digest(split)}) + "\n")
    done = {r["id"] for r in load_results(name, split)}
    start = time.time()
    with path.open("a") as out:
        for case in cases:
            if case["id"] in done:
                continue
            if time.time() - start > max_seconds:
                break
            row = play(case, policy, searcher, loop, max_retries, inject)
            out.write(json.dumps(row) + "\n")
            out.flush()
            done.add(case["id"])
    return len(done & {c["id"] for c in cases}), len(cases)
