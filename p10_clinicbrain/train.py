"""LoRA fine-tuning on a CPU: a short loop you can read from top to bottom.

What it is: load the base model, add small trainable matrices to the attention
layers, and train them on whole calls. Loss counts only the model's own turns.
Why it exists: the prompt says what to do. Training makes it a habit. The base
weights stay frozen, so what the model already knows stays put.
Full-scale path (not run here): --base-model <1-4B model> --load-4bit on a GPU.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

from p10_clinicbrain import ADAPTER_DIR, BASE_MODEL_DIR, SEED
from p10_clinicbrain.datagen import with_system
from p10_clinicbrain.prompts import render

IGNORE = -100                  # label value that the loss skips
WARMUP_STEPS = 4
DECISION = re.compile(r'"name": "(\w+)|"category": "(\w+)')   # the words that decide what happens next


# [S20] Predict everything, but grade only the turns the model has to produce. Most graded tokens are
# brackets and copied words, so the tool name and the category get extra weight.
def encode(turns: list[dict], tokenizer, max_len: int, decision_weight: float = 1.0) -> tuple[list[int], list[int], list[float]]:
    ids: list[int] = []
    labels: list[int] = []
    weights: list[float] = []

    def add(text: str, graded: bool):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = [m.span(m.lastindex) for m in DECISION.finditer(text)] if graded else []
        ids.extend(enc["input_ids"])
        labels.extend(enc["input_ids"] if graded else [IGNORE] * len(enc["input_ids"]))
        weights.extend(decision_weight if any(lo < end and start < hi for lo, hi in spans) else float(graded)
                       for start, end in enc["offset_mapping"])

    for turn in with_system(turns):
        if turn.get("train"):
            add("<|im_start|>assistant\n", False)
            add(turn["content"] + "<|im_end|>", True)
            add("\n", False)
        else:
            add(render([turn], add_generation_prompt=False), False)
    return ids[:max_len], labels[:max_len], weights[:max_len]


def load_model(base_model: str, load_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM
    if load_4bit:                                      # QLoRA: needs a GPU and bitsandbytes
        from transformers import BitsAndBytesConfig
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(base_model, quantization_config=config, device_map="auto")
    return AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)


def learning_rate(step: int, steps: int, peak: float) -> float:
    """Short warm-up, then a cosine slide to one tenth of the peak."""
    if step < WARMUP_STEPS:
        return peak * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, steps - WARMUP_STEPS)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


# [S21] y = W x + (alpha / r) * B (A x). Only A and B learn.
def train(dataset: list, name: str, steps: int, accum: int, rank: int, alpha: int, lr: float, targets: list[str],
          max_len: int, threads: int, abort_min: float, base_model: str | None = None, load_4bit: bool = False,
          decision_weight: float = 1.0) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    base_model = base_model or str(BASE_MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    examples = [encode(turns, tokenizer, max_len, decision_weight) for turns in dataset]
    model = get_peft_model(load_model(base_model, load_4bit),
                           LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0, task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    counts = {"trainable": sum(p.numel() for p in trainable), "total": total}
    print(f"trainable {counts['trainable']:,} of {total:,} weights ({100 * counts['trainable'] / total:.2f}%)", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    order = list(range(len(examples)))
    random.Random(SEED).shuffle(order)
    history, start, tokens_seen, aborted = [], time.time(), 0, False
    for step in range(steps):
        batch = [examples[order[(step * accum + i) % len(order)]] for i in range(accum)]
        graded = sum(sum(weights[1:]) for _, _, weights in batch)
        loss_sum = 0.0
        for ids, labels, weights in batch:
            loss = _graded_loss(model, torch.tensor([ids]), torch.tensor(labels), torch.tensor(weights), graded)
            loss.backward()
            loss_sum += loss.item()
            tokens_seen += len(ids)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, lr)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        elapsed = time.time() - start
        history.append({"step": step + 1, "loss": round(loss_sum, 4), "seconds": round(elapsed, 1)})
        print(f"step {step + 1:3d}/{steps}  loss {loss_sum:.4f}  {tokens_seen / elapsed:5.0f} tokens/s  {elapsed / 60:4.1f} min", flush=True)
        if elapsed > abort_min * 60:
            aborted = True
            print(f"ABORTED at the {abort_min} minute limit after {step + 1} steps", flush=True)
            break
    out = Path(ADAPTER_DIR) / name
    model.save_pretrained(out)
    info = {"name": name, "rank": rank, "alpha": alpha, "lr": lr, "targets": targets, "decision_weight": decision_weight, "steps_done": len(history), "steps_planned": steps,
            "aborted": aborted, "examples": len(examples), "tokens": tokens_seen, "minutes": round((time.time() - start) / 60, 2),
            "history": history} | counts
    (out / "training.json").write_text(json.dumps(info))
    return info


def _graded_loss(model, ids, labels, weights, graded: float):
    """Cross-entropy on graded positions only, so the big output layer runs on few tokens."""
    import torch
    keep = (labels[1:] != IGNORE).nonzero().squeeze(1)
    inner = model.get_base_model()
    hidden = inner.model(input_ids=ids.to(inner.device), use_cache=False).last_hidden_state[0, keep]
    losses = torch.nn.functional.cross_entropy(inner.lm_head(hidden), labels[1:][keep].to(hidden.device), reduction="none")
    return (losses * weights[1:][keep].to(hidden.device)).sum() / graded
