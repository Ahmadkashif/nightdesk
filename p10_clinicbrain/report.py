"""The 8 a.m. list: what the front desk opens instead of a pile of messages."""
from __future__ import annotations

from p10_clinicbrain.console import heading, table

SHORT = {"date_of_birth": "born", "pharmacy": "pharmacy", "symptom_duration": "how long", "callback_number": "call back"}


def morning_list(records: list[dict]) -> None:
    heading(f"8 a.m. list: {len(records)} records, urgent and clinical first")
    rows = []
    for r in records:
        fields = r["fields"]
        status = "ready" if r["complete"] else "NEEDS " + ", ".join(SHORT[m] for m in r["missing"])
        rows.append([r["received_at"], r["category"] + (" (paged)" if r["paged"] else ""), fields.get("date_of_birth", "-"),
                     fields.get("callback_number", "-"), fields.get("pharmacy") or fields.get("symptom_duration") or "-", status])
    table(["time", "category", "born", "call back", "pharmacy / how long", "status"], rows)
