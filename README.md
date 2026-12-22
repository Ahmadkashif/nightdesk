# Nightdesk

Takes overnight medical messages and hands the front desk complete records at 8 a.m.

P10 of a 20-build voice AI portfolio: **Clinic Agent Brain**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Medical practices that use after-hours answering services, and the services themselves.

**The problem, in their words** (paraphrased from research notes): "Every overnight message lands at 8 a.m. as one list, and the front desk spends the first hour re-keying and calling back."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p10_clinicbrain demo
./vl -m pytest p10_clinicbrain -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p10.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
