# Nightdesk

Takes overnight medical messages and hands the front desk complete records at 8 a.m.

P10 of a 20-build voice AI portfolio: **Clinic Agent Brain**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Medical practices that use after-hours answering services, and the services themselves.

**The problem, in their words** (paraphrased from research notes): "Every overnight message lands at 8 a.m. as one list, and the front desk spends the first hour re-keying and calling back."

**Status:** Built and tested on synthetic calls. **Not safe for real callers:** it missed 4 of 22 urgent test calls.

## What it does

A caller speaks (text for now). A small language model, Qwen2.5-0.5B-Instruct with a LoRA fine-tune, picks one of five tools at each step: classify the message, check the required fields, page the on-call clinician, write the record, or search the practice's policies. The code checks every call before it runs. If a detail is missing, the agent asks for it while the caller is still on the line.

All names, numbers, messages and policies are invented. Pages go to a local table. Nothing is sent anywhere.

## Results on the test set

148 cases (110 messages, 38 questions), scored once. Three bugs were fixed later: see [Changed after the test run](#changed-after-the-test-run). The ranges are 95% intervals.

| Count | Result | Range |
|---|---|---|
| Urgent calls **not** paged | 4 of 22 | 7% to 39% |
| Routine calls that paged (every one wakes the on-call clinician) | 5 of 88 | 3% to 13% |
| Records complete on the first pass | 90 of 110 | 74% to 88% |
| Policy questions answered | 4 of 23 | 7% to 37% |
| Policy questions handed off, though the documents hold the answer | 16 of 23 | 49% to 84% |

| | Prompt only (74 cases) | LoRA (same 74) | Rules, no model (148) | LoRA (148) |
|---|---|---|---|---|
| Records complete | 0.07 | 0.89 | 0.62 | **0.82** |
| Right category | 0.00 | 0.95 | 0.71 | **0.90** |
| Valid tool calls | 0.33 | 1.00 | 1.00 | 0.99 |

- **Against the rules** the fine-tuned model completes 0.20 more records (0.10 to 0.31, paired bootstrap).
- **The rules score on dev** was 0.619 at first and 0.698 after the red-flag list was widened. The widening was done on dev, after the model runs.
- **The red-flag list** caught 13 of 13 urgent dev calls after that, and 7 of 22 on test. It was overfitted by hand, and it added nothing to the model on test.
- **A rank-8 model was also tried.** On dev it answered more policy questions (7 of 13 against 3) and paged fewer routine calls (2% against 10%). It caught fewer urgent calls (8 of 13 against 9) and invented some answers, so the rank-16 model was kept.
- **One policy answer was wrong.** The model said controlled medicines can be refilled at night. The policy says they cannot.
- **Speed.** The first sentence takes a median of 8.8 s on a routine turn and 4.5 s on a policy question. The target was 1 s. Red-flag calls take 5 ms. Measured on 8 logical CPUs that share physical cores with other work.
- **Quantized to Q4_K_M,** the model is 398 MB, down from 994 MB. On 74 cases no loss could be measured (+0.014, from -0.03 to +0.07).

The training and test calls were written by the same author, so expect lower scores on real messages.

## Changed after the test run

The test set was scored once. After that, the 30-call demo showed three bugs that the tests had missed. I fixed them and gave each one a test.

1. **"I don't know" was saved as a pharmacy.** The record was then marked ready.
2. **A rescued record had an empty summary.** This is the record the code saves when the model fails.
3. **The 911 line was missing** when only the model paged. The caller never heard "hang up and call 911".

I also changed the `bad-json` fault switch, so it only breaks tool calls. It is off in every scored run.

**Which numbers are from before the fixes:** all the model scores on this page, the speed figures and the paired comparisons. **From after the fixes:** the demo, the six fault runs and the unit tests.

**Do the fixes move a score?**

- **Rules:** I ran dev and test again with the fixed code. No score moved.
- **LoRA, 148 cases:** I fed the saved model outputs through the fixed code, with no model run. The result is the same: 4 of 22 urgent calls not paged, 5 of 88 routine calls paged, 90 of 110 records complete, 4 of 23 policy questions answered. The original run stays the headline.
- **How far that check goes:** 136 of the 148 cases could be replayed. In those, the fixed code shows the model exactly the same input at every step. The other 12 keep their saved score, because the saved text stops at 200 characters. No caller in those 12 says "I don't know", so the first fix has nothing to act on.
- **One label changes.** Case m015 is still incomplete, but its error is now a missing pharmacy and not a wrong one. The saved error list shows the old label.
- **Prompt only and 16-bit, 74 cases each:** no score moved in the replay. One question in each run could not be checked, which is at most 1 case in 74.
- **Fixes 2 and 3** change what is saved as a summary and what is said. No score reads the summary, and the 911 line comes after the page is sent.

Run the check with `./vl -m p10_clinicbrain.evals.replay test_lora_q4_model_free_0shot`. The output for both versions is in `p10_clinicbrain/outputs/run_replay.txt`.

## Run it

From this folder:

```
./vl -m p10_clinicbrain demo                        # a night of 30 calls and the 8 a.m. list (231 s in my run)
./vl -m p10_clinicbrain chat --arm lora --show-trace # be the caller
./vl -m p10_clinicbrain eval --arm rules --split dev # the baseline, no model needed
./vl -m p10_clinicbrain serve --arm lora             # POST /chat on 127.0.0.1, streamed
./vl -m pytest p10_clinicbrain -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, matplotlib, torch (CPU), transformers, FastAPI and the packages in `requirements-extra.txt`.

**Extra packages:** see `requirements-extra.txt`. `sentencepiece` 0.2.3 is there because llama.cpp's converter imports it. Do not install llama.cpp's own requirements file. It would change the installed versions.

**Downloads,** all kept in `data/nightdesk/` and never committed:

| Item | Size | Licence |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 995 MB | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 91 MB | Apache-2.0 |
| llama.cpp source, tag `b13604`, for the GGUF converter | 215 MB unpacked | MIT |

To build the model yourself (about 17 minutes on 8 threads):

```
./vl -m p10_clinicbrain train --name lora
./vl -m p10_clinicbrain export --arm lora --quant q4
```

A 1.5B model with QLoRA needs a GPU. The flags are there (`--base-model`, `--load-4bit`) but have not been run.

## Limits

- The agent routes and records. It never gives medical advice.
- The red-flag list was written for a demo. It is not a clinical protocol.
- The $1.25 to $2.00 a minute quoted for answering services comes from vendor blogs.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p10.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
