"""Nightdesk (P10): an after-hours medical message agent that routes, asks and records.

What it is: constants shared by every module: paths, model ids, seeds, limits.
Why it exists: the front desk starts at 8 a.m. with a pile of half-filled
messages. This package takes the call, asks for what is missing while the
caller is still on the line, and leaves finished records.
This file imports nothing heavy, so P18 can import `tools` and `schemas` alone.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR.parent / "data" / "nightdesk"      # shared, never committed
OUTPUT_DIR = PACKAGE_DIR / "outputs"
KB_DIR = PACKAGE_DIR / "kb"
CASES_DIR = PACKAGE_DIR / "evals" / "cases"

BASE_MODEL_DIR = DATA_DIR / "qwen2.5-0.5b-instruct"
EMBEDDER_DIR = DATA_DIR / "minilm"
GGUF_DIR = DATA_DIR / "gguf"
ADAPTER_DIR = DATA_DIR / "adapters"
LLAMA_CPP_DIR = DATA_DIR / "llama.cpp"

PRACTICE_NAME = "Larkspur Lane Family Medicine"            # invented
SEED = 7
CONTEXT_TOKENS = 2048
MAX_STEPS_PER_TURN = 6                                     # tool calls allowed before a handoff
MAX_RETRIES = 2                                            # repairs of one bad tool call
FIRST_SENTENCE_BUDGET_MS = 1000
RETRIEVAL_BUDGET_MS = 100
