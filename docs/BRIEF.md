# Customer brief: P10 Clinic Agent Brain (Nightdesk)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Domain changed, decided 22 Dec

**Customer:** Medical practices that use after-hours answering services, and the services themselves

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Every overnight message lands at 8 a.m. as one list, and the front desk spends the first hour re-keying and calling back."

**Evidence:** Sourced industry. Research vault entry `niches/answering-services/medical-after-hours/fix.md`.

## What changes in the build

- Decided 22 Dec: the dental receptionist knowledge base is replaced by after-hours medical message intake.
- Tools: `classify_message` (refill, appointment, clinical, billing, urgent), `check_required_fields` (date of birth, pharmacy, symptom duration, callback number), `write_record` (EHR-ready JSON) and `page_on_call`.
- While the caller is still on the line, the agent asks for any field that is missing.
- An eval set of 150+ synthetic overnight messages, some of them missing a field, with dev/test splits. RAG, the LoRA versus prompt-only comparison and CPU serving stay as specced.

## The demo you show

Run a night of 30 synthetic calls in text mode. The agent asks "which pharmacy?" when it needs to, and the 8 a.m. list comes out as structured records.

## The number that answers the pain

The share of records complete on the first pass (no callback needed), category accuracy and schema-valid tool calls, prompt-only against LoRA.

## Interview line

> The expensive part isn't the overnight call, it's the morning callback, so I measure the records that need no callback.

## Limits and guardrails

- Synthetic messages only, with no real patient data.
- The agent routes and records; it never gives clinical advice. Urgent detection leans toward paging.
- The $1.25-2.00 a minute comes from vendor blogs.
