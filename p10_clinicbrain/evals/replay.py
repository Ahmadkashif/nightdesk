"""Score the saved model outputs again with today's code. No model runs.

The saved text stops at 200 characters. Where only the closing brackets are missing they are put back.
Where more is missing the case can't be replayed, so it is listed and its saved score is kept.
The last line is a hash of every message the model would be shown in the replayed cases. If two versions of
the code give the same hash, the model would have seen the same input at every step of those cases.

Run: ./vl -m p10_clinicbrain.evals.replay test_lora_q4_model_free_0shot
"""
import argparse
import hashlib
import json
import re

from p10_clinicbrain.evals.build_cases import load
from p10_clinicbrain.evals.metrics import headline
from p10_clinicbrain.evals.run import load_results, play
from p10_clinicbrain.retrieval import Retriever
from p10_clinicbrain.schemas import QUESTIONS
from p10_clinicbrain.caller import ScriptedCaller

SAVED_CHARS = 200
CLOSE = "\n</tool_call>"
SCORES = ("complete", "category_ok", "tool_right", "tool_steps", "valid", "field_ok", "page", "correct", "wrong_values")


def mend(text: str) -> tuple[str, bool]:
    """Close a tool call that was cut by the saving. The flag says that some of its content is lost."""
    if len(text) < SAVED_CHARS or not text.lstrip().startswith("<tool_call>"):
        return text, False
    for size in range(len(CLOSE), 0, -1):
        if text.endswith(CLOSE[:size]):
            return text + CLOSE[size:], False
    return text + CLOSE, True


class Replay:
    """Stands in for the model: gives back the saved outputs in order and keeps what it was shown."""

    def __init__(self, texts: list[str]):
        mended = [mend(text) for text in texts]
        self.texts, self.lost = [text for text, _ in mended], any(lost for _, lost in mended)
        self.shown: list[str] = []
        self.log: list[dict] = []

    def decide(self, messages, *args, **kwargs) -> str:
        self.shown.append(json.dumps(messages))
        return self.texts[len(self.shown) - 1] if len(self.shown) <= len(self.texts) else ""

    def stream(self, messages, *args, **kwargs):
        yield self.decide(messages)


def caller_did_not_know(case: dict, said: str) -> bool:
    """True if the caller ever answered with "I don't know" or "I don't have that"."""
    caller = ScriptedCaller(case)
    heard = [case["text"]] + [caller.reply(question) or "" for question in QUESTIONS.values() if question in said]
    return bool(re.search(r"don.?t (know|have|remember)|not sure|no idea", " ".join(heard), re.I))


def asked_text(row: dict) -> str:
    """The agent's questions in a saved row: messages keep the field names, questions keep the words."""
    return row.get("said") or " ".join(QUESTIONS[field] for field in row.get("asked") or [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="a saved run, for example test_lora_q4_model_free_0shot")
    parser.add_argument("--split", default="test", choices=("test", "dev"))
    args = parser.parse_args()
    saved = load_results(args.name, args.split)
    saved = {row["id"]: row for row in (saved if isinstance(saved, list) else saved.values())}
    search, digest = Retriever("hybrid").as_tool(), hashlib.sha256()
    rows, changed, kept, unsure, inputs = [], [], [], [], 0
    for case in (c for c in load(args.split) if c["id"] in saved):
        old = saved[case["id"]]
        model = Replay([step[2] for step in old["steps"]])
        new = play(case, model, search, "model", 2, None)
        if model.lost:
            kept.append(case["id"])
            unsure += [case["id"]] if caller_did_not_know(case, asked_text(old)) else []
        else:
            inputs += len(model.shown)
            digest.update("".join(model.shown).encode())
            changed += [f"{case['id']} {key}: {old[key]} -> {new[key]}" for key in SCORES if key in old and old[key] != new[key]]
        rows.append(old if model.lost else new)
    print(f"{args.name}: {len(rows)} cases, {len(rows) - len(kept)} replayed")
    print("saved score kept, because the saved text is cut:", ", ".join(kept) or "none")
    print("  of these, the caller said they didn't know something:", ", ".join(unsure) or "none")
    print("changed:", "; ".join(changed) or "nothing")
    for (label, *before), (_, *after) in zip(headline(list(saved.values())), headline(rows)):
        print(f"  {label:<34} saved {before[0]:>3} of {before[1]:<4} replayed {after[0]:>3} of {after[1]}")
    print(f"{inputs} model inputs, sha256 {digest.hexdigest()[:16]}")


if __name__ == "__main__":
    main()
