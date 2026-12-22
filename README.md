# Nightdesk

Takes overnight medical messages and hands the front desk complete records at 8 a.m.

P10 of the voice AI study track: **Clinic Agent Brain**. Private repo.

**Customer:** Medical practices that use after-hours answering services, and the services themselves.

**Their pain:** "Every overnight message lands at 8 a.m. as one list, and the front desk spends the first hour re-keying and calling back."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p10_clinicbrain demo
./vl -m pytest p10_clinicbrain -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p10.html`
- `CLAUDE.md`: the rules the building agent follows.
