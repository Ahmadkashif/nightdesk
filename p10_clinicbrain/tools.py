"""The five tools, over SQLite. No model, no torch, no web server.

What it is: `ToolBox.run(call_id, name, args)` validates a tool call and runs it.
Why it exists: this is the part that changes the world, so it has to be boring:
validated input, one record per call, one page per call, safe to retry.
P18 imports this file unchanged and puts a phone line in front of it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from p10_clinicbrain.safety import strip_orders
from p10_clinicbrain.schemas import QUESTIONS, TOOL_MODELS, missing_fields
from p10_clinicbrain.validate import clean_value, is_grounded

ON_CALL = ("on-call clinician", "backup clinician")     # roles, not people
PRIORITY = {"urgent": 1, "clinical": 2, "refill": 3, "appointment": 4, "billing": 5}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS calls   (call_id TEXT PRIMARY KEY, received_at TEXT, heard TEXT DEFAULT '',
                                    category TEXT, fields TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS records (call_id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pages   (call_id TEXT PRIMARY KEY, reason TEXT, contact TEXT, source TEXT, attempts INTEGER);
"""


class ToolTimeout(RuntimeError):
    """The tool did its work but the answer never came back."""


class ToolBox:
    """Tool state for one night. `searcher(query) -> list of passages` is plugged in."""

    def __init__(self, db_path: str | Path = ":memory:", searcher: Callable[[str], list[dict]] | None = None,
                 check_grounding: bool = True, inject: str | None = None):
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA_SQL)
        self.searcher = searcher
        self.check_grounding = check_grounding
        self.inject = inject
        self.rejected: list[tuple[str, str, str]] = []   # (call_id, field, value) nobody said
        self._timed_out: set[str] = set()

    def open_call(self, call_id: str, received_at: str = "") -> None:
        self.db.execute("INSERT OR IGNORE INTO calls (call_id, received_at) VALUES (?, ?)", (call_id, received_at))
        self.db.commit()

    def hear(self, call_id: str, text: str) -> None:
        """Keep the caller's own words. They ground every field and go in the record."""
        self.db.execute("UPDATE calls SET heard = trim(heard || char(10) || ?) WHERE call_id = ?", (text, call_id))
        self.db.commit()

    def call(self, call_id: str) -> dict:
        row = self.db.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown call {call_id}")
        return dict(row) | {"fields": json.loads(row["fields"])}

    # [S6] Every tool call goes through this one door.
    def run(self, call_id: str, name: str, args: dict) -> dict:
        if name not in TOOL_MODELS:
            return {"error": f"unknown tool {name}"}
        try:
            parsed = TOOL_MODELS[name].model_validate(args)
        except ValidationError as error:
            first = error.errors()[0]
            return {"error": f"{'.'.join(map(str, first['loc'])) or 'arguments'}: {first['msg']}"}
        return getattr(self, f"_{name}")(call_id, parsed)

    def _classify_message(self, call_id: str, args) -> dict:
        self.db.execute("UPDATE calls SET category = ? WHERE call_id = ?", (args.category, call_id))
        self.db.commit()
        return {"category": args.category}

    def _check_required_fields(self, call_id: str, args) -> dict:
        """Clean, ground and merge the new values, then say what is still missing."""
        call = self.call(call_id)
        fields = call["fields"]
        for field, raw in args.fields.model_dump(exclude_none=True).items():
            value = clean_value(field, raw)
            if value is None:
                continue
            if self.check_grounding and not is_grounded(raw, call["heard"]):
                self.rejected.append((call_id, field, raw))
                continue
            fields[field] = value
        category = "urgent" if call["category"] == "urgent" else args.category    # never downgrade urgent
        self.db.execute("UPDATE calls SET fields = ?, category = ? WHERE call_id = ?",
                        (json.dumps(fields), category, call_id))
        self.db.commit()
        missing = missing_fields(category, fields)
        return {"missing": missing} | ({"ask": QUESTIONS[missing[0]]} if missing else {})

    # [S7] INSERT OR IGNORE on call_id: a retry finds the first record and stops.
    def _write_record(self, call_id: str, args) -> dict:
        call = self.call(call_id)
        category = call["category"] or "clinical"         # unsure goes to a clinician, not to billing
        missing = missing_fields(category, call["fields"])
        body = {"call_id": call_id, "received_at": call["received_at"], "category": category,
                "priority": PRIORITY[category], "fields": call["fields"], "missing": missing,
                "complete": not missing, "paged": self.page_for(call_id) is not None,
                "summary": args.summary, "caller_words": call["heard"], "synthetic": True}
        self.db.execute("INSERT OR IGNORE INTO records VALUES (?, ?)", (call_id, json.dumps(body)))
        self.db.commit()
        if self.inject == "tool-timeout" and call_id not in self._timed_out:
            self._timed_out.add(call_id)
            raise ToolTimeout("write_record: no answer after 5 s")
        return {"saved": True, "complete": not missing}

    def _page_on_call(self, call_id: str, args, source: str = "model") -> dict:
        """Page once per call. If the first contact fails, page the backup."""
        if self.page_for(call_id):
            return {"paged": True, "already": True}
        attempt = 2 if self.inject == "page-fail" else 1
        self.db.execute("INSERT OR IGNORE INTO pages VALUES (?, ?, ?, ?, ?)",
                        (call_id, args.reason, ON_CALL[attempt - 1], source, attempt))
        self.db.commit()
        return {"paged": True, "contact": ON_CALL[attempt - 1], "attempts": attempt}

    def _search_kb(self, call_id: str, args) -> dict:
        passages = []
        for passage in (self.searcher(args.query) if self.searcher else []):
            text, _ = strip_orders(passage["text"])
            if text:
                passages.append(text)
        return {"found": bool(passages), "passages": passages}

    def page_from_code(self, call_id: str, reason: str) -> dict:
        """The red-flag list pages here. It does not ask the model first."""
        return self._page_on_call(call_id, TOOL_MODELS["page_on_call"](reason=reason), source="red-flag list")

    def page_for(self, call_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM pages WHERE call_id = ?", (call_id,)).fetchone()
        return dict(row) if row else None

    def record(self, call_id: str) -> dict | None:
        row = self.db.execute("SELECT body FROM records WHERE call_id = ?", (call_id,)).fetchone()
        return json.loads(row["body"]) if row else None

    def records(self) -> list[dict]:
        """The 8 a.m. list: urgent first, then clinical, then the rest."""
        rows = [json.loads(r["body"]) for r in self.db.execute("SELECT body FROM records")]
        return sorted(rows, key=lambda r: (r["priority"], r["received_at"], r["call_id"]))
