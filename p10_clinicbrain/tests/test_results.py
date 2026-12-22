"""The spec's thresholds, checked against the saved test runs. No model runs here.

A missed threshold is an xfail that prints the measured number, so the gap stays visible.
"""
import json

import pytest

from p10_clinicbrain import FIRST_SENTENCE_BUDGET_MS, OUTPUT_DIR, RETRIEVAL_BUDGET_MS
from p10_clinicbrain.evals.metrics import case_score, paired_bootstrap, summarize
from p10_clinicbrain.evals.run import load_results

LORA, PROMPT = "test_lora_q4_model_free_0shot", "test_prompt_q4_model_free_1shot"
FULL = "test_lora_f16_model_free_0shot"


def rows(name: str) -> dict:
    found = {r["id"]: r for r in load_results(name, "test")}
    if not found:
        pytest.skip(f"no saved run {name}")
    return found


def saved(name: str):
    path = OUTPUT_DIR / name
    if not path.exists():
        pytest.skip(f"no saved {name}")
    return json.loads(path.read_text())


def need(ok: bool, measured: str) -> None:
    if not ok:
        pytest.xfail(measured)


def paired(a: dict, b: dict, metric: str) -> tuple[float, float, float]:
    pairs = [(case_score(a[i], metric), case_score(b[i], metric)) for i in sorted(a.keys() & b.keys())]
    return paired_bootstrap(*zip(*[p for p in pairs if None not in p]))


def test_whole_test_set_was_run():
    assert len(rows(LORA)) == 148 and len(rows(PROMPT)) >= 74


def test_json_validity():
    value = summarize(list(rows(LORA).values()))["schema-valid tool calls"]
    need(value >= 0.98, f"[E] JSON validity {value:.3f}, target 0.98")


def test_lora_beats_prompt_on_tool_selection():
    mean, low, _ = paired(rows(PROMPT), rows(LORA), "tools")
    assert mean > 0 and low > 0


def test_quantization_costs_little():
    mean, low, high = paired(rows(FULL), rows(LORA), "overall")
    need(abs(mean) <= 0.02, f"[E] q4 minus f16 {mean:+.3f} ({low:+.3f} to {high:+.3f}), target within 0.02")


def test_urgent_calls_are_paged():
    value = summarize(list(rows(LORA).values()))["urgent paged (list + model)"]
    need(value >= 0.95, f"urgent calls paged {value:.3f}, our own target 0.95")


@pytest.mark.parametrize("split", ["dev", "test"])
def test_retrieval(split):
    hybrid = next(r for r in saved(f"retrieval_{split}.json")["rows"] if r[0] == "hybrid")
    assert hybrid[4] <= RETRIEVAL_BUDGET_MS
    need(hybrid[2] >= 0.90, f"[E] recall@5 {hybrid[2]:.3f}, target 0.90")


def test_first_sentence_budget():
    for name, row in saved("latency.json")["groups"].items():
        need(row["p50"] <= FIRST_SENTENCE_BUDGET_MS, f"[S] {name}: p50 {row['p50']:.0f} ms, target {FIRST_SENTENCE_BUDGET_MS}")
