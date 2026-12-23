"""Tool schemas: the contract between the language model and the code.

What it is: one Pydantic model per tool, the category list, and the table that
says which fields each category needs. `tool_schemas()` exports JSON Schema.
Why it exists: a model writes text. A schema turns "looks like JSON" into
"is a call we can run", and rejects everything else before it does harm.
P18 imports this file unchanged, so it knows nothing about models or servers.
"""
from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["refill", "appointment", "clinical", "billing", "urgent"]
FieldName = Literal["date_of_birth", "pharmacy", "symptom_duration", "callback_number"]
CATEGORIES: tuple[str, ...] = get_args(Category)
FIELD_NAMES: tuple[str, ...] = get_args(FieldName)

# [S1] The one place that decides when a record is complete.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "refill": ("date_of_birth", "pharmacy", "callback_number"),
    "clinical": ("date_of_birth", "symptom_duration", "callback_number"),
    "appointment": ("date_of_birth", "callback_number"),
    "billing": ("date_of_birth", "callback_number"),
    "urgent": ("callback_number",),
}

QUESTIONS: dict[str, str] = {
    "date_of_birth": "What is the patient's date of birth?",
    "pharmacy": "Which pharmacy should we use?",
    "symptom_duration": "How long has this been going on?",
    "callback_number": "What number should we call you back on?",
}


class StrictModel(BaseModel):
    """Reject unknown keys: an invented argument is an error, not a surprise."""
    model_config = ConfigDict(extra="forbid")


class CallerFields(StrictModel):
    """Values copied from the caller's words. Absent means not said."""
    date_of_birth: str | None = Field(None, max_length=60)
    pharmacy: str | None = Field(None, max_length=60)
    symptom_duration: str | None = Field(None, max_length=60)
    callback_number: str | None = Field(None, max_length=90)


class ClassifyMessage(StrictModel):
    """Record what kind of message this is."""
    category: Category


class CheckRequiredFields(StrictModel):
    """Check the caller's details and list the ones still missing."""
    category: Category
    fields: CallerFields


class WriteRecord(StrictModel):
    """Save the finished record for the morning list."""
    summary: str = Field(min_length=3, max_length=240)


class PageOnCall(StrictModel):
    """Page the on-call clinician now."""
    reason: str = Field(min_length=3, max_length=160)


class SearchKb(StrictModel):
    """Look up a practice policy."""
    query: str = Field(min_length=2, max_length=160)


TOOL_MODELS: dict[str, type[StrictModel]] = {
    "classify_message": ClassifyMessage,
    "check_required_fields": CheckRequiredFields,
    "write_record": WriteRecord,
    "page_on_call": PageOnCall,
    "search_kb": SearchKb,
}


def tool_schemas() -> list[dict]:
    """JSON Schemas in the common function-calling layout.

    `call_id` is missing on purpose. The server adds it, so a model can never
    write into another caller's record.
    """
    return [{"type": "function",
             "function": {"name": name, "description": model.__doc__.strip(),
                          "parameters": model.model_json_schema()}}
            for name, model in TOOL_MODELS.items()]


def missing_fields(category: str, fields: dict[str, str]) -> list[str]:
    return [name for name in REQUIRED_FIELDS[category] if not fields.get(name)]
