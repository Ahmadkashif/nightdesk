"""The prompt, the ChatML layout, and the grammar for tool calls.

What it is: one system prompt shared by the prompt-only and LoRA arms, the
renderer that adds Qwen's special tokens, and a GBNF grammar built from the
tool schemas.
Why it exists: if two arms had different prompts, a better score could come
from the prompt and not from the training.
"""
from __future__ import annotations

import json
import re

from p10_clinicbrain import PRACTICE_NAME
from p10_clinicbrain.schemas import CATEGORIES, FIELD_NAMES, TOOL_MODELS

# [S10] Short on purpose: every token here is read again in each training example.
SYSTEM = f"""You take after-hours phone messages for {PRACTICE_NAME}. Never give medical advice.
Answer every caller with a tool call. Tools:
classify_message(category): first step for a message. refill, appointment, clinical, billing, or urgent for danger to life
page_on_call(reason): only for urgent, right after classify_message
check_required_fields(category, fields): fields are date_of_birth, pharmacy, symptom_duration, callback_number. Copy the caller's exact words. Leave out what was not said
write_record(summary): last step, when nothing is missing
search_kb(query): first step for a question about the practice. Then answer in one sentence using only the passages
Format:
<tool_call>
{{"name": "classify_message", "arguments": {{"category": "refill"}}}}
</tool_call>"""

# Worked example for the prompt-only arm (`--shots 1`). Invented, not in any case file.
SHOT = [
    {"role": "user", "content": "Hi, Nils Overby, May 6 1970. My ear hurts since Sunday."},
    {"role": "assistant", "content": '<tool_call>\n{"name": "classify_message", "arguments": {"category": "clinical"}}\n</tool_call>'},
    {"role": "tool", "content": '{"category": "clinical"}'},
    {"role": "assistant", "content": '<tool_call>\n{"name": "check_required_fields", "arguments": {"category": "clinical", '
                                     '"fields": {"date_of_birth": "May 6 1970", "symptom_duration": "since Sunday"}}}\n</tool_call>'},
    {"role": "tool", "content": '{"missing": ["callback_number"]}'},
    {"role": "assistant", "content": "What number should we call you back on?"},
    {"role": "user", "content": "555-0190"},
    {"role": "assistant", "content": '<tool_call>\n{"name": "check_required_fields", "arguments": {"category": "clinical", '
                                     '"fields": {"callback_number": "555-0190"}}}\n</tool_call>'},
    {"role": "tool", "content": '{"missing": []}'},
    {"role": "assistant", "content": '<tool_call>\n{"name": "write_record", "arguments": {"summary": "Ear pain since Sunday."}}\n</tool_call>'},
    {"role": "tool", "content": '{"saved": true}'},
    {"role": "assistant", "content": "Thank you. Your message is saved."},
]
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def call_text(name: str, args: dict) -> str:
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


def render(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """ChatML, the layout Qwen was tuned on. Tool results go back as user turns."""
    parts = []
    for m in messages:
        if m["role"] == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(parts) + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def parse_call(text: str) -> tuple[str, dict] | str | None:
    """Return (name, args), an error string for a broken call, or None for plain text."""
    match = TOOL_CALL_RE.search(text)
    raw = match.group(1) if match else (text.strip() if text.strip().startswith("{") else None)
    if raw is None:
        return None
    try:
        body = json.loads(raw)
        name, args = body["name"], body["arguments"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "not a valid JSON tool call"
    return (name, args) if isinstance(name, str) and isinstance(args, dict) else "not a valid JSON tool call"


# [S11] At each step the sampler may only pick tokens that keep the text inside this grammar.
def grammar(tools: list[str] | None = None, allow_text: bool = False) -> str:
    tools = tools or list(TOOL_MODELS)
    categories = " | ".join(f'"\\"{c}\\""' for c in CATEGORIES)
    # Fields in a fixed order, each optional: f0 (", " f1)? ... written as one rule per start.
    pairs = [f'"\\"{name}\\": " str' for name in FIELD_NAMES]
    starts = [" ".join([pairs[i]] + [f'(", " {p})?' for p in pairs[i + 1:]]) for i in range(len(pairs))]
    rules = {
        "classify_message": '"{\\"category\\": " cat "}"',
        "check_required_fields": '"{\\"category\\": " cat ", \\"fields\\": {" fields? "}}"',
        "write_record": '"{\\"summary\\": " str "}"',
        "page_on_call": '"{\\"reason\\": " str "}"',
        "search_kb": '"{\\"query\\": " str "}"',
    }
    options = " | ".join(f'"{name}\\", \\"arguments\\": " {name.replace("_", "-")}' for name in tools)
    lines = [f'root ::= call{" | text" if allow_text else ""}',
             f'call ::= "<tool_call>\\n{{\\"name\\": \\"" ({options}) "}}\\n</tool_call>"',
             f"cat ::= {categories}", f"fields ::= {' | '.join(starts)}",
             'str ::= "\\"" [^"\\\\\\n]{3,90} "\\""', "text ::= [^<{\\n] [^<\\n]*"]
    return "\n".join(lines + [f"{name.replace('_', '-')} ::= {rules[name]}" for name in tools])
