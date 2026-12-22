"""The scripted caller: says one message, then answers only what it is asked.

Why it exists: "did the agent ask?" can only be measured if silence costs
something. Details the agent never asks for stay missing.
"""
from __future__ import annotations

from p10_clinicbrain.schemas import QUESTIONS


class ScriptedCaller:
    def __init__(self, case: dict):
        self.case = case

    def reply(self, agent_text: str) -> str | None:
        """Answer the question in agent_text, or None when there is nothing to answer."""
        for field, question in QUESTIONS.items():
            if question in agent_text:
                return self.case.get("answers", {}).get(field) or self._repeat(field)
        return None

    def _repeat(self, field: str) -> str:
        """The agent asked for something already said: the caller says it again."""
        value = self.case.get("truth", {}).get(field)
        return f"I said, {value}." if value else "I don't know, sorry."
