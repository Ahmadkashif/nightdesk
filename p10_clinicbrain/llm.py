"""The model on a CPU: llama.cpp, a quantized GGUF file, greedy decoding.

What it is: a thin wrapper that streams text, applies a grammar when asked, and
times every request. The same prefix is not read twice (prompt cache).
Why it exists: 0.5 billion weights at 4 bits fit in about 400 MB, small enough
to answer on an ordinary CPU. P9 builds the KV cache this relies on from scratch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from p10_clinicbrain import CONTEXT_TOKENS, GGUF_DIR, SEED
from p10_clinicbrain.prompts import SHOT, SYSTEM, grammar, render

MAX_NEW_TOKENS = 110
DEFAULT_THREADS = 4            # fewer than the 8 shared cores: less waiting for busy neighbours


@dataclass
class Generation:
    text: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    new_tokens: int = 0
    prompt_tokens: int = 0


@dataclass
class LlamaPolicy:
    """Chooses the next step by asking the language model."""
    arm: str = "prompt"
    quant: str = "q4"
    use_grammar: bool = False
    shots: int = 0
    threads: int = DEFAULT_THREADS
    prompt_cache: bool = True
    log: list[Generation] = field(default_factory=list)

    def __post_init__(self):
        import llama_cpp
        self._lib = llama_cpp
        self.path = Path(GGUF_DIR) / f"{self.arm}-{self.quant}.gguf"
        if not self.path.exists():
            raise SystemExit(f"{self.path.name} is missing. Run: ./vl -m p10_clinicbrain export --arm {self.arm} --quant {self.quant}")
        self.model = llama_cpp.Llama(str(self.path), n_ctx=CONTEXT_TOKENS, n_threads=self.threads,
                                     n_threads_batch=self.threads, seed=SEED, verbose=False)
        self._grammars: dict = {}

    def _grammar(self, tools, allow_text):
        key = (tuple(tools or ()), allow_text)
        if key not in self._grammars:
            self._grammars[key] = self._lib.LlamaGrammar.from_string(grammar(tools, allow_text), verbose=False)
        return self._grammars[key]

    # [S12] Stream tokens and note when the first one arrives (TTFT).
    def stream(self, messages: list[dict], tools=None, allow_text=True, constrain=None) -> Iterator[str]:
        history = [{"role": "system", "content": SYSTEM}] + (SHOT if self.shots else []) + messages
        prompt = render(history)
        if not self.prompt_cache:
            self.model.reset()
        use_grammar = self.use_grammar if constrain is None else constrain
        result, start = Generation(), time.perf_counter()
        chunks = self.model.create_completion(
            prompt, max_tokens=MAX_NEW_TOKENS, temperature=0.0, stop=["<|im_end|>"], stream=True,
            grammar=self._grammar(tools, allow_text) if use_grammar else None)
        for chunk in chunks:
            piece = chunk["choices"][0]["text"]
            if not piece:
                continue
            result.ttft_ms = result.ttft_ms or (time.perf_counter() - start) * 1000
            result.text += piece
            result.new_tokens += 1
            yield piece
        result.total_ms = (time.perf_counter() - start) * 1000
        self.log.append(result)

    def decide(self, messages: list[dict], tools=None, allow_text=True, constrain=None) -> str:
        return "".join(self.stream(messages, tools, allow_text, constrain)).strip()
