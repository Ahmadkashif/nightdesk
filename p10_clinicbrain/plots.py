"""Figures for the deck, drawn from saved results only.

What it is: reads the JSON files in outputs/ and draws. It never runs a model.
Why it exists: a plot that can be redrawn from saved numbers can be checked.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p10_clinicbrain import OUTPUT_DIR
from p10_clinicbrain.evals.metrics import headline, wilson
from p10_clinicbrain.evals.run import load_results

INK, BLUE, GREY, RED = "#22303c", "#2f6f9f", "#a9b4bd", "#b5483a"
RULES, PROMPT, LORA = "test_rules", "test_prompt_q4_model_free_1shot", "test_lora_q4_model_free_0shot"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "text.color": INK})


def _save(figure, name: str) -> Path:
    path = Path(OUTPUT_DIR) / f"{name}.png"
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def loss_curves() -> Path:
    figure, axes = plt.subplots(figsize=(7, 3.4))
    for name, color, text in (("v1r8", GREY, "v1: every token counts the same"), ("v2r8", BLUE, "v2: rank 8"), ("v2r16", RED, "v2: rank 16, frozen")):
        history = json.loads((OUTPUT_DIR / f"training_{name}.json").read_text())["history"]
        axes.plot([h["seconds"] / 60 for h in history], [h["loss"] for h in history], color=color, label=text)
    axes.set(xlabel="minutes of training", ylabel="training loss", yscale="log")
    axes.legend(frameon=False)
    return _save(figure, "loss")


def arms() -> Path:
    """Shares on the cases all three arms ran, with 95% intervals."""
    runs = {name: {r["id"]: r for r in load_results(run, "test")} for name, run in (("rules", RULES), ("prompt only", PROMPT), ("LoRA", LORA))}
    shared = set.intersection(*(set(r) for r in runs.values()))
    messages = [i for i in sorted(shared) if runs["LoRA"][i]["kind"] == "message"]
    figure, axes = plt.subplots(figsize=(7, 3.4))
    for offset, (name, color) in enumerate((("rules", GREY), ("prompt only", RED), ("LoRA", BLUE))):
        for x, key in enumerate(("complete", "category_ok")):
            hits = sum(bool(runs[name][i][key]) for i in messages)
            low, high = wilson(hits, len(messages))
            share = hits / len(messages)
            axes.bar(x + (offset - 1) * 0.26, share, 0.24, color=color, label=name if x == 0 else None)
            axes.errorbar(x + (offset - 1) * 0.26, share, [[share - low], [high - share]], color=INK, capsize=3, lw=1)
    axes.set(xticks=[0, 1], xticklabels=["complete on first pass", "right category"], ylim=(0, 1), ylabel=f"share of {len(messages)} test messages")
    axes.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return _save(figure, "arms")


def paging() -> Path:
    """Who catches the urgent calls: the list, the model, or both."""
    rows = [r for r in load_results(LORA, "test") if r["kind"] == "message"]
    urgent = [r for r in rows if r["category"] == "urgent"]
    counts = [("both", sum(r["page_list"] and r["page_model"] for r in urgent), BLUE),
              ("model only", sum(r["page_model"] and not r["page_list"] for r in urgent), "#7fa9c6"),
              ("list only", sum(r["page_list"] and not r["page_model"] for r in urgent), GREY),
              ("not paged", sum(not r["page"] for r in urgent), RED)]
    figure, axes = plt.subplots(figsize=(7, 1.7))
    left = 0
    for name, count, color in counts:
        axes.barh(0, count, left=left, color=color)
        if count:
            axes.text(left + count / 2, 0, f"{count}\n{name}", ha="center", va="center", fontsize=9, color="white" if color != GREY else INK)
        left += count
    axes.set(yticks=[], xlabel=f"{len(urgent)} urgent test calls")
    return _save(figure, "paging")


def headline_json() -> Path:
    path = Path(OUTPUT_DIR) / "headline.json"
    path.write_text(json.dumps({run: headline(load_results(run, "test")) for run in (RULES, PROMPT, LORA)}, indent=1))
    return path


def draw_all() -> list[Path]:
    return [loss_curves(), arms(), paging(), headline_json()]
