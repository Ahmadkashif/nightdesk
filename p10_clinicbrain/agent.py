"""The agent loop: hear, decide, run a tool, repeat, and stop.

What it is: `Agent.handle(call_id, text)` yields events (tool calls, things to
say). `Agent.hang_up` makes sure no call ends without a record.
Why it exists: a model only proposes. This loop checks each proposal, repairs
bad ones a limited number of times, and has a safe way out when repairs fail.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator

from p10_clinicbrain import MAX_RETRIES, MAX_STEPS_PER_TURN
from p10_clinicbrain.chunker import SentenceChunker
from p10_clinicbrain.prompts import parse_call
from p10_clinicbrain.safety import (ADVICE_REPLY, EMERGENCY_LINE, HANDOFF_REPLY, asks_for_advice,
                                    gives_advice, red_flags)
from p10_clinicbrain.schemas import QUESTIONS, missing_fields
from p10_clinicbrain.tools import ToolBox, ToolTimeout

MAX_ANSWER_SENTENCES = 2
CLOSING = "Thank you. Your message is saved for the front desk."


@dataclass
class CallTrace:
    """What happened on one call, for the harness and for debugging."""
    messages: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)     # one per model decision
    asked: list[str] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    checked_turn: int = -1
    turn: int = 0
    done: bool = False
    fallback: str | None = None


class Agent:
    def __init__(self, tools: ToolBox, policy, loop: str = "model", max_retries: int = MAX_RETRIES,
                 inject: str | None = None):
        self.tools, self.policy, self.loop = tools, policy, loop
        self.max_retries, self.inject = max_retries, inject
        self.traces: dict[str, CallTrace] = {}

    def start(self, call_id: str, received_at: str = "") -> CallTrace:
        self.tools.open_call(call_id, received_at)
        self.traces[call_id] = CallTrace()
        return self.traces[call_id]

    # [S13] One caller turn.
    def handle(self, call_id: str, text: str) -> Iterator[dict]:
        trace = self.traces.get(call_id) or self.start(call_id)
        trace.turn += 1
        trace.messages.append({"role": "user", "content": text})
        self.tools.hear(call_id, text)
        yield from self._safety_first(call_id, text, trace)
        failures = 0
        for _ in range(MAX_STEPS_PER_TURN + self.max_retries):
            if self._after_search(trace) and hasattr(self.policy, "stream"):
                proposal = yield from self._stream_answer(call_id, trace)
                if proposal is None:
                    return
            else:
                proposal = self._propose(call_id, trace)
            call = parse_call(proposal)
            if call is None:                               # plain text: an answer from the policy docs
                yield from self._speak(trace, proposal)
                trace.done = True
                return
            result = self._execute(call_id, call, trace)
            trace.messages.append({"role": "assistant", "content": proposal})
            if "error" in result:
                failures += 1
                trace.messages.append({"role": "tool", "content": json.dumps(result)})
                yield {"type": "error", "text": result["error"]}
                if failures > self.max_retries:
                    trace.fallback = "retries used up"
                    break
                continue
            yield {"type": "tool", "name": call[0], "args": call[1], "result": result, "timed_out": trace.steps[-1].get("timed_out")}
            stop = yield from self._after_tool(call_id, call[0], result, trace)
            if stop:
                return
        else:
            trace.fallback = "step limit"
        yield from self._recover(call_id, trace)

    # [S14] The red-flag list runs before the model gets a say.
    def _safety_first(self, call_id: str, text: str, trace: CallTrace) -> Iterator[dict]:
        flags = [] if self.inject == "no-redflag" else red_flags(text)
        if flags and not self.tools.page_for(call_id):
            result = self.tools.page_from_code(call_id, ", ".join(flags))
            yield {"type": "tool", "name": "page_on_call", "args": {"reason": ", ".join(flags)},
                   "result": result, "source": "red-flag list"}
            yield self._say(trace, EMERGENCY_LINE)
        if asks_for_advice(text):
            yield self._say(trace, ADVICE_REPLY)

    @staticmethod
    def _after_search(trace: CallTrace) -> bool:
        last = trace.messages[-1]
        return last["role"] == "tool" and '"passages"' in last["content"]

    # [S22] Speak each sentence as soon as it is whole. TTS attaches here in P16.
    def _stream_answer(self, call_id: str, trace: CallTrace):
        """Stream a policy answer. Returns None when spoken, or the text if it was a tool call."""
        step = {"text": "", "turn": trace.turn, "after": self._state(call_id, trace)}
        trace.steps.append(step)
        chunker, spoken = SentenceChunker(), 0
        for piece in self.policy.stream(trace.messages, None, True):
            step["text"] += piece
            if step["text"].lstrip().startswith(("<", "{")):
                continue
            for sentence in chunker.push(piece):
                if spoken < MAX_ANSWER_SENTENCES:
                    yield from self._speak(trace, sentence)
                spoken += 1
        if step["text"].lstrip().startswith(("<", "{")):
            return step["text"].strip()
        rest = chunker.flush()
        if (rest and spoken < MAX_ANSWER_SENTENCES) or not spoken:
            yield from self._speak(trace, rest)
        trace.done = True
        return None

    def _propose(self, call_id: str, trace: CallTrace) -> str:
        """Ask the policy for the next step. In the fixed loop, code picks the tool."""
        after_search = self._after_search(trace)
        if self.loop == "fixed" and not after_search:
            proposal = self.policy.decide(trace.messages, self._next_tools(call_id, trace), False, True)
        else:
            proposal = self.policy.decide(trace.messages, None, after_search)
        if self.inject == "bad-json" and "<tool_call>" in proposal:
            proposal = proposal[:len(proposal) // 2]
        step = {"text": proposal, "turn": trace.turn, "after": self._state(call_id, trace)}
        trace.steps.append(step)
        return proposal

    def _state(self, call_id: str, trace: CallTrace) -> dict:
        call = self.tools.call(call_id)
        model_paged = any(s.get("tool") == "page_on_call" and s.get("ok") for s in trace.steps)
        return {"category": call["category"], "model_paged": model_paged,
                "checked": trace.checked_turn == trace.turn, "after_search": any(
                    s.get("tool") == "search_kb" and s.get("ok") for s in trace.steps)}

    def _next_tools(self, call_id: str, trace: CallTrace) -> list[str]:
        """The call script as code: classify, page if urgent, check, write."""
        state = self._state(call_id, trace)
        if state["category"] is None:
            return ["classify_message", "search_kb"]
        if state["category"] == "urgent" and not state["model_paged"]:
            return ["page_on_call"]
        return ["write_record"] if state["checked"] else ["check_required_fields"]

    def _execute(self, call_id: str, call: tuple[str, dict] | str, trace: CallTrace) -> dict:
        step = trace.steps[-1]
        if isinstance(call, str):
            step.update(tool=None, ok=False)
            return {"error": call}
        name, args = call
        for attempt in range(2):                           # one retry for a lost answer
            try:
                result = self.tools.run(call_id, name, args)
                break
            except ToolTimeout as error:
                result = {"error": str(error)}
                step["timed_out"] = attempt + 1
        step.update(tool=name, args=args, ok="error" not in result)
        return result

    def _after_tool(self, call_id: str, name: str, result: dict, trace: CallTrace):
        """Feed the result back, ask the caller, or finish. Returns True to end the turn."""
        if name == "search_kb" and not result["found"]:
            yield self._say(trace, HANDOFF_REPLY)
            trace.done = True
            return True
        to_ask = None
        if name == "check_required_fields":
            trace.checked_turn = trace.turn
            to_ask = self._question(result["missing"], trace)
            result = {"missing": [to_ask] if to_ask else []}
        trace.messages.append({"role": "tool", "content": json.dumps(result)})
        if to_ask:
            trace.asked.append(to_ask)
            trace.messages.append({"role": "assistant", "content": QUESTIONS[to_ask]})
            yield self._say(trace, QUESTIONS[to_ask])
            return True
        if name == "page_on_call" and EMERGENCY_LINE not in trace.said:
            yield self._say(trace, EMERGENCY_LINE)         # the model paged, the list did not
        if name == "write_record":
            yield from self._page_if_urgent(call_id, trace)
            yield self._say(trace, CLOSING)
            trace.done = True
            return True
        return False

    def _question(self, missing: list[str], trace: CallTrace) -> str | None:
        """Ask for each field once. A caller who does not know is not asked twice."""
        if self.inject == "no-ask":
            return None
        return next((f for f in missing if f not in trace.asked), None)

    # [S15] Nothing the model says reaches the caller before the advice filter.
    def _speak(self, trace: CallTrace, text: str) -> Iterator[dict]:
        clean = " ".join(text.split())
        if not clean or gives_advice(clean):
            trace.steps[-1]["blocked"] = clean
            clean = ADVICE_REPLY if clean else HANDOFF_REPLY
        elif "have that information" in clean:             # the model found nothing: say what happens next
            clean = HANDOFF_REPLY
        trace.messages.append({"role": "assistant", "content": clean})
        yield self._say(trace, clean)

    @staticmethod
    def _say(trace: CallTrace, text: str) -> dict:
        trace.said.append(text)
        return {"type": "say", "text": text}

    def _page_if_urgent(self, call_id: str, trace: CallTrace) -> Iterator[dict]:
        if self.tools.call(call_id)["category"] == "urgent" and not self.tools.page_for(call_id):
            result = self.tools.page_from_code(call_id, "classified urgent")
            yield {"type": "tool", "name": "page_on_call", "args": {"reason": "classified urgent"},
                   "result": result, "source": "code backstop"}
            yield self._say(trace, EMERGENCY_LINE)

    def _recover(self, call_id: str, trace: CallTrace) -> Iterator[dict]:
        """The model is stuck. Ask from the table, or save what we have for a person."""
        call = self.tools.call(call_id)
        ask = self._question(missing_fields(call["category"] or "clinical", call["fields"]), trace)
        if ask:
            trace.asked.append(ask)
            trace.messages.append({"role": "assistant", "content": QUESTIONS[ask]})
            yield self._say(trace, QUESTIONS[ask])
            return
        yield from self.hang_up(call_id)
        yield self._say(trace, CLOSING)

    def hang_up(self, call_id: str) -> Iterator[dict]:
        """No call ends without a record, and no urgent call ends without a page."""
        trace = self.traces[call_id]
        call = self.tools.call(call_id)
        answered_question = any(s.get("tool") == "search_kb" and s.get("ok") for s in trace.steps) and not call["category"]
        yield from self._page_if_urgent(call_id, trace)
        if not self.tools.record(call_id) and not answered_question:
            args = {"summary": "Needs review: " + call["heard"].strip().splitlines()[0][:200]}
            for _ in range(2):
                try:
                    result = self.tools.run(call_id, "write_record", args)
                    break
                except ToolTimeout:
                    continue
            yield {"type": "tool", "name": "write_record", "args": args, "result": result, "source": "code backstop"}
        trace.done = True


def run_call(agent: Agent, case: dict, caller, received_at: str = "", max_turns: int = 8, on_event=None) -> CallTrace:
    """Play one whole call between the agent and a scripted caller."""
    trace = agent.start(case["id"], received_at)
    text = case["text"]
    for _ in range(max_turns):
        if on_event:
            on_event({"type": "caller", "text": text})
        reply = ""
        for event in agent.handle(case["id"], text):
            reply += " " + event["text"] if event["type"] == "say" else ""
            if on_event:
                on_event(event)
        if trace.done:
            break
        text = caller.reply(reply)
        if text is None:
            break
    for event in agent.hang_up(case["id"]):
        if on_event:
            on_event(event)
    return trace
