"""How long until the caller hears something? Timed through the real server.

What it is: sends caller turns to POST /chat and notes when each stage ends.
Why it exists: silence on a phone line feels like a dropped call. The budget
is one second to the first full sentence.
"""
from __future__ import annotations

import json
import statistics
import time

import requests

from p10_clinicbrain import OUTPUT_DIR
from p10_clinicbrain.agent import Agent
from p10_clinicbrain.console import SHARED, heading, load_average, table
from p10_clinicbrain.evals.build_cases import load
from p10_clinicbrain.server import HOST, create_app, start_in_thread
from p10_clinicbrain.tools import ToolBox


def first_sentence_ms(url: str, call_id: str, text: str) -> float:
    """Time to the first `say` event. Reads on to the end, so the next call starts on an idle model."""
    start, first = time.perf_counter(), float("nan")
    with requests.post(url, json={"call_id": call_id, "text": text}, stream=True, timeout=170) as reply:
        for line in reply.iter_lines():
            if line == b"event: say" and first != first:   # NaN is the only value not equal to itself
                first = (time.perf_counter() - start) * 1000
    return first


def p95(values: list[float]) -> float:
    return sorted(values)[min(len(values) - 1, int(0.95 * len(values)))]


def measure(policy, searcher, loop: str, n: int, budget_ms: int, port: int, label: str) -> None:
    agent = Agent(ToolBox(searcher=searcher), policy, loop=loop)
    server, thread = start_in_thread(create_app(agent), port)
    url = f"http://{HOST}:{port}/chat"
    first_sentence_ms(url, "warmup", "Hello, what are your hours?")
    dev = load("dev")
    groups = {"policy question": [c for c in dev if c["kind"] == "answer"],
              "routine message": [c for c in dev if c.get("category") not in (None, "urgent")],
              "red-flag message": [c for c in dev if c.get("category") == "urgent"]}
    load_before, rows, saved = load_average(), [], {}
    for name, cases in groups.items():
        times = [first_sentence_ms(url, f"{name[:3]}-{i}", c["text"]) for i, c in enumerate(cases[:n])]
        p50, high = statistics.median(times), p95(times)
        print(f"{name}: " + " ".join(f"{t:.0f}" for t in times) + f" ms, load {load_average()}", flush=True)
        saved[name] = {"p50": p50, "p95": high, "n": len(times)}
        rows.append([name, len(times), round(p50), round(high), "yes" if p50 <= budget_ms else "NO"])
    tokens = [(g.new_tokens - 1) / ((g.total_ms - g.ttft_ms) / 1000) for g in policy.log if g.new_tokens > 5]
    ttft = [g.ttft_ms for g in policy.log]
    server.should_exit = True
    thread.join(5)
    heading(f"Request sent to first full sentence received. {label}. Load {load_before}, {SHARED}")
    table(["caller turn", "calls", "p50 ms", "p95 ms", f"p50 within {budget_ms} ms"], rows)
    print(f"inside those turns: first token p50 {statistics.median(ttft):.0f} ms, p95 {p95(ttft):.0f} ms; {statistics.median(tokens):.0f} tokens/s")
    (OUTPUT_DIR / "latency.json").write_text(json.dumps({"budget_ms": budget_ms, "load": load_before, "label": label, "groups": saved,
                                                         "ttft_p50": statistics.median(ttft), "ttft_p95": p95(ttft)}))
