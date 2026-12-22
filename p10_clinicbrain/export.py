"""From training weights to one small file a CPU can serve.

What it is: merge the LoRA adapter into the base model, convert to GGUF with
llama.cpp's own script, then quantize with the llama.cpp library.
Why it exists: f16 stores each weight in 16 bits. Q4_K_M aims for
about 4 to 5, in blocks that share a scale. This model lands near 6.4, because
its 896-wide layers do not fit the 256-wide blocks and fall back to a larger format. Less memory to read means more tokens a second.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

from p10_clinicbrain import ADAPTER_DIR, BASE_MODEL_DIR, DATA_DIR, GGUF_DIR, LLAMA_CPP_DIR

FILE_TYPES = {"q4": 15, "q8": 7}             # llama.cpp ids: 15 = Q4_K_M, 7 = Q8_0
QUANT_THREADS = 8


def merge(adapter: str):
    """W_merged = W + (alpha / r) * B A. After this there is no extra work per token."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    target = DATA_DIR / "merged"
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_DIR, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR / adapter).merge_and_unload()
    model.to(torch.float16).save_pretrained(target)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        shutil.copy(BASE_MODEL_DIR / name, target / name)
    return target


def to_f16(source, out) -> None:
    env = os.environ | {"PYTHONPATH": str(LLAMA_CPP_DIR / "gguf-py")}
    done = subprocess.run([sys.executable, str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"), str(source),
                           "--outfile", str(out), "--outtype", "f16"], env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("GGUF conversion failed:\n" + done.stderr[-2500:])


def quantize(source, out, quant: str) -> None:
    import llama_cpp
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype, params.nthread = FILE_TYPES[quant], QUANT_THREADS
    code = llama_cpp.llama_model_quantize(str(source).encode(), str(out).encode(), params)
    if code:
        raise SystemExit(f"quantization failed with code {code}")


def export(arm: str, quant: str, adapter: str) -> list[tuple[str, float, float]]:
    """Returns (step, seconds, size in MB) rows."""
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    rows, f16 = [], GGUF_DIR / f"{arm}-f16.gguf"

    def timed(label, function, *args, size_of=None):
        start = time.time()
        result = function(*args)
        rows.append((label, time.time() - start, size_of.stat().st_size / 1e6 if size_of else 0.0))
        return result

    if not f16.exists():
        source = BASE_MODEL_DIR if arm == "prompt" else timed("merge adapter", merge, adapter)
        timed("convert to f16", to_f16, source, f16, size_of=f16)
        shutil.rmtree(DATA_DIR / "merged", ignore_errors=True)
    if quant != "f16":
        out = GGUF_DIR / f"{arm}-{quant}.gguf"
        timed(f"quantize to {quant}", quantize, f16, out, quant, size_of=out)
    return rows
