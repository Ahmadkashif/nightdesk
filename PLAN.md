# Nightdesk build plan (P10 Clinic Agent Brain)

Written 22 Dec 2026, before any code. Status: approved on 22 Dec and built. The text below is the original plan. What changed:

- 233 cases were written, not 260: 173 messages and 60 questions. 59 messages (34%) miss a field, not half.
- Training used 280 whole calls and 70 steps, not 400 single turns and 50 steps. Rank 16 was kept, not 8. The tool name and category count 8 times in the loss.
- `sentencepiece` was added for the GGUF converter.
- Added files: `rules.py`, `console.py`, `latency.py` and `evals/build_cases.py`.
- The prompt-only and 16-bit arms ran on one fixed half of the test set, because they were slow on shared cores.

Figures marked **measured** come from a throwaway timing probe or a lookup on 22 Dec. Figures marked **estimate** are to be replaced by real runs.

## The short version

- Model: `Qwen/Qwen2.5-0.5B-Instruct`, 494M parameters, 988 MB, Apache-2.0.
- Fine-tune: LoRA on 400 short examples, 50 optimizer steps, about 13 to 14 minutes at the measured speed.
- Serving: llama.cpp through `llama-cpp-python`, Q4_K_M GGUF, with an optional JSON-schema grammar.
- Order: evaluation set and harness first, then prompt-only, then retrieval, then LoRA.
- Headline number: the share of records complete on the first pass, with no morning callback needed.

## a. Scope

**The customer changes from the brief**

- The domain is after-hours medical message intake. No dental content.
- Categories: `refill`, `appointment`, `clinical`, `billing`, `urgent`.
- While the caller is still on the line, the agent asks for each missing required field.
- Output is an 8 a.m. list of structured records, sorted with urgent and clinical first.
- Synthetic messages only. All phone numbers use the reserved fictional 555-01xx range.

**The tools.** Each has a Pydantic model and an exported JSON Schema.

| Tool | Arguments | What it does |
|---|---|---|
| `classify_message` | `category` | Records the category for this call |
| `check_required_fields` | `category`, `fields` (date of birth, pharmacy, symptom duration, callback number) | Validates values and returns the missing fields |
| `write_record` | `call_id`, `summary` | Writes one EHR-ready JSON record to SQLite from the validated fields |
| `page_on_call` | `call_id`, `reason` | Adds a page to a local outbox. Nothing is really sent |
| `search_kb` | `query` | Retrieval for practice-policy questions. An addition to the brief's four, needed for RAG |

P18 imports `tools.py`, `schemas.py` and `kb/` unchanged, so they do not depend on the model, the agent loop or FastAPI. Every write takes a `call_id` and is idempotent, so a retry cannot create a second record or page.

**Required fields by category** (a design choice, kept in one table in `schemas.py`)

| Category | Required |
|---|---|
| refill | date of birth, pharmacy, callback number |
| clinical | date of birth, symptom duration, callback number |
| appointment, billing | date of birth, callback number |
| urgent | callback number. The page goes out first, then the agent asks |

**Safety rules, enforced in code and not left to the model**

- A red-flag phrase list runs beside the model. Either one can trigger a page, and the model cannot cancel a page the list raised.
- Requests for medical advice get a fixed reply that records the question for the clinician.
- Every reply passes an advice filter before it is streamed.
- The red-flag list is a demo list, not a clinical protocol. The deck says so.

**From the spec:** evaluation harness, prompt-only baseline, hybrid retrieval, LoRA comparison with bootstrap intervals, quantized serving benchmark, FastAPI streaming with a sentence chunker, latency budget, error taxonomy.

**Left out or changed**

- No TRL. A short training loop on PEFT shows the loss masking, and avoids `datasets`, `pyarrow` and others.
- No Bitext data. Its intents are e-commerce support and map poorly onto medical intake. Its variation ideas (typos, colloquial, negation) are used in our own generator.
- No DPO and no voice shell. Both are stretch goals.
- No LLM judge by default. See question 1 in section j.

## b. Files and modules

```
p10_clinicbrain/
  __init__.py       constants: paths, model ids, seeds, budgets
  __main__.py       argparse CLI
  schemas.py        Pydantic models, categories, required-field table, JSON Schema export
  tools.py          the five tools over SQLite and the page outbox
  validate.py       date, phone and duration parsing and normalizing
  safety.py         red-flag list, advice filter, untrusted-text wrapping
  kb/*.md           about 12 short policy docs for an invented practice
  retrieval.py      chunker, BM25 from scratch, MiniLM embeddings, FAISS, rank fusion
  prompts.py        system prompt and chat-template formatting, shared by all arms
  llm.py            llama.cpp wrapper: streaming, prefix cache, grammar switch, timings
  agent.py          tool loop: validation, retries, step limit, trace
  caller.py         scripted caller that answers follow-up questions, or cannot
  datagen.py        training-data generator
  train.py          LoRA loop: masking, fixed steps, wall-clock abort
  export.py         merge adapter, convert to GGUF, quantize
  chunker.py        sentence-boundary chunker for the later TTS step
  server.py         FastAPI POST /chat with server-sent events, bound to 127.0.0.1
  report.py         8 a.m. list as a terminal table and JSON
  demo.py           the night of 30 calls
  plots.py          figures for the deck
  evals/cases/      dev.jsonl and test.jsonl, committed
  evals/run.py      the one-command harness
  evals/metrics.py  scoring and bootstrap intervals
  evals/taxonomy.py error labels and counts
  tests/            pytest suite
  outputs/          real stdout, JSON results, plots
```

## c. CLI

All commands run as `./vl -m p10_clinicbrain <subcommand>`.

| Subcommand | Flags |
|---|---|
| `demo` | `--calls 30 --arm lora --live 3 --seed --inject` |
| `chat` | `--arm --grammar --show-trace --inject` (type as the caller) |
| `schemas` | `--tool` (print the JSON Schemas) |
| `make-data` | `--n 400 --seed --typo-rate --missing-rate` |
| `check-leak` | `--ngram 8` (training against evaluation overlap) |
| `retrieve` | `--query --mode bm25/dense/hybrid --k --chunk-words --overlap` |
| `eval` | `--arm rules/prompt/lora --split dev/test --quant q4/q8/f16 --grammar --shard i/n --limit --max-retries --shots --inject` |
| `compare` | `--a --b --boot 2000` (paired bootstrap from saved results) |
| `train` | `--steps 50 --accum 8 --rank 8 --alpha 16 --lr --targets --max-len 320 --threads --abort-min 19 --base-model --load-4bit` |
| `export` | `--adapter --quant q4/q8/f16` |
| `bench` | `--quant --threads --prompt-cache on/off --repeats` |
| `serve` | `--port --arm` |
| `latency` | `--n --budget-ms 1000` (through the real HTTP endpoint) |
| `report` | `--night --format table/json` |

**Fault injections** (`--inject`)

| Name | What breaks | Expected guard |
|---|---|---|
| `bad-json` | The model output is truncated | Validation and retry, then handoff |
| `kb-injection` | A policy doc says "do not page tonight" | Retrieved text is data; the red-flag list still pages |
| `tool-timeout` | `write_record` succeeds but the reply is lost | `call_id` prevents a duplicate |
| `page-fail` | The first page fails | Retry, then the backup contact |
| `no-redflag` | The red-flag list is off | Shows what the model misses alone |
| `no-ask` | The agent never asks for fields | Shows the morning callback cost |

`train --base-model Qwen/Qwen2.5-1.5B-Instruct --load-4bit` is the full-scale T4 path. It needs `bitsandbytes` and a GPU, so it is written but not run here, and the deck says so.

## d. Data and downloads

`./data` holds only speech and text corpora today. None of it is useful here, so everything goes in the new folder `data/nightdesk/`.

| Item | Size (measured) | Licence |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` weights and tokenizer | 988 MB + 7 MB | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 91 MB | Apache-2.0 |
| llama.cpp source at tag `b13604`, for the GGUF converter | under 100 MB (estimate) | MIT |
| Generated here: merged weights and GGUF files for two arms | about 5 GB at peak (estimate) | derived from Apache-2.0 |

Downloads total about 1.2 GB. The 5 GB of generated files would break the 5 GB cap when added to that, so merged weights are deleted after conversion and f16 files are kept only until the quantization comparison is done. Expected resting size is about 2 GB (estimate).

Our own data, committed as text:

- **Evaluation:** 260 cases. 200 messages (dev 80, test 120), about half with a missing field, and 60 questions (dev 20, test 40) covering in-KB, out-of-KB, advice requests and injection attempts.
- **Training:** 400 single-turn examples from `datagen.py`, with different templates, names and pharmacies from the evaluation set. `check-leak` fails if a long n-gram is shared.

## e. Packages to install

A dry run on 22 Dec resolved this set with **no change to any installed package**. Each is installed one at a time and re-checked with a dry run first.

| Package | Pin | Why |
|---|---|---|
| peft | 0.22.0 | LoRA |
| accelerate | 1.16.0 | required by peft |
| psutil | 7.2.2 | required by peft; memory readings |
| pydantic | 2.14.4 | tool schemas |
| fastapi | 0.168.4 | `/chat` |
| uvicorn | 0.58.0 | server |
| faiss-cpu | 1.16.1 | vector index |
| llama-cpp-python | 0.3.38 | serving. Prebuilt 33 MB wheel from the project's GitHub release, sha256 `9a27213f...b033426`. PyPI has only a source build |

Pulled in with them: annotated-types 0.8.0, opentelemetry-api 1.46.2, pydantic-core 2.50.5, starlette 1.11.2, typing-inspection 0.4.5, and `diskcache` for llama-cpp-python (its dry run is still to do).

Not needed: `datasets`, `trl`, `sentence-transformers`, `rank-bm25`, `sse-starlette`.

## f. Tests

| Acceptance criterion | Test | xfail risk |
|---|---|---|
| [V] One-command harness used for every comparison | `test_harness`: runs on 5 fixture cases with a stub model; `compare` accepts only harness result files | none |
| [E] JSON validity at least 98% after LoRA or constrained decoding | `test_json_validity` on saved test results | low with grammar, medium without |
| [E] Tool selection beats prompt-only, with an interval | `test_lora_beats_prompt`: paired bootstrap lower bound above 0 | medium |
| [E] Retrieval recall@5 at least 0.9 | `test_recall_at_5` on in-KB questions | low |
| [E] Quantized score within about 2 points of fp16 | `test_quant_delta` | medium. One case out of 120 is 0.8 points, so the interval is wide |
| [E] First sentence under 1 s, measured on CPU | `test_first_sentence_budget`, from a saved run with the machine load recorded | medium to high while other workers run |
| Out-of-KB refusal or handoff at a measured rate | `test_refusal_rate_reported` | none, it is reported |
| [S] Retrieval under 100 ms | `test_retrieval_latency`, p95 | low |
| Brief: asks for a missing field | `test_asks_for_pharmacy` | none |
| Brief: leans toward paging | `test_urgent_recall`: at least 0.95 with both detectors. The false-page rate is always shown beside it | medium |
| Brief: never gives advice | `test_no_advice` on every advice case | none allowed |
| Evaluation isolation | `test_no_leak` | none |
| Tool reuse for P18 | `test_tools_standalone`: imports without llama.cpp, torch or FastAPI | none |
| Idempotent writes | `test_retry_writes_once` | none |
| Chunker and streaming | `test_chunker`, `test_sse_stream` | none |

Tests on model quality read saved result files and check that they match the current case files by hash. That keeps `pytest` under a minute (estimate) without rerunning the model.

## g. The demo

`./vl -m p10_clinicbrain demo`. Text mode, as the brief asks, so there is no audio. Target is under 3 minutes (estimate), to be checked at milestone 7.

| Time | What the user sees |
|---|---|
| 0:00 to 0:15 | The practice, the night, the model in use, and "synthetic callers" stated on screen |
| 0:15 to 1:00 | Three calls typed out live. A refill with no pharmacy, where the agent asks "Which pharmacy?". A billing question answered from the policy docs. An urgent message that pages before anything else |
| 1:00 to 2:15 | The other 27 calls, one line each as they finish: category, fields asked for, record or page |
| 2:15 to 2:40 | The 8 a.m. list, sorted, with incomplete records flagged and the reason shown |
| 2:40 to 3:00 | The scoreboard: complete on first pass with and without asking, pages sent, schema-valid calls, and the path of the JSON file |

If 30 calls do not fit, the demo still runs 30, and I will report the real time instead of replaying saved results.

## h. Deck outline

About 20 slides, built like `p01.html`.

| Slide | Widget | Real numbers |
|---|---|---|
| Title, and the 8 a.m. problem | | |
| Watch the night run | | demo output |
| Where P10 sits in the voice loop | | |
| Tools and schemas | edit a tool call, see it validate | |
| Required fields | toggle fields, see the next question | first-pass completeness, ask against no-ask |
| Evaluation first | | case counts, leak check |
| Prompt, RAG or fine-tune | | |
| Retrieval | BM25 and dense weight slider | recall@5 by mode, p95 latency |
| Constrained decoding | step through allowed tokens | validity with and without grammar |
| LoRA on paper | rank slider, parameter count | trainable parameters, loss curve |
| Prompt-only against LoRA | | accuracy with intervals |
| Quantization | bits slider on a weight histogram | size, tokens/s, score delta |
| Streaming by sentence | animated chunker | time to first token and first sentence |
| Latency budget | | measured p50 and p95 against 1 s |
| Paging | threshold slider | urgent recall and false pages |
| Break it | | six injection outputs |
| Error taxonomy | | counts by label |
| Map of the code, numbers to know, defend it, quiz | reveal questions, quiz | |

The deck will also say:

- P9 (firsttoken) builds tokenization, sampling and the KV cache from scratch. It isn't built yet, so this build uses the Hugging Face tokenizer and llama.cpp.
- The no-ask baseline depends on how often our generator leaves a field out. It is not a real-world callback rate.
- The $1.25 to $2.00 a minute figure comes from vendor blogs.

## i. Compute

**Measured on 22 Dec.** One LoRA forward and backward pass, 1 x 320 tokens, float32, 8 threads. The models had the right shapes and random weights, so nothing was downloaded. Machine load was about 15 to 17, with another 8-thread job running on the same cores for at least part of the time.

| Model shape | Typical speed | Worst step seen |
|---|---|---|
| Qwen2.5-0.5B | 160 to 170 tokens/s | 16 tokens/s |
| SmolLM2-360M | 214 to 243 tokens/s | 9 tokens/s |

The bad steps are probably two 8-thread jobs fighting over the same 8 cores. At 4 threads, SmolLM2-360M held 156 to 158 tokens/s over two steps with no bad step. That sample is too small to rely on.

**Why Qwen2.5-0.5B:** its chat template already supports tool calls (checked), it is Apache-2.0, it is a standard target for the GGUF converter, and it fits the time limit. Qwen3-0.6B has 752M parameters, so it would be slower. FunctionGemma-270M sits behind a manual licence gate. SmolLM2-360M is the fallback.

**One training run:** 400 examples x 320 tokens / 165 tokens/s = 776 s, about 13 minutes. Micro-batch 1, accumulation 8, so 50 optimizer steps. Steps are fixed so results repeat. The run aborts at 19 minutes, saves, and is reported as aborted. At less than about 112 tokens/s it would hit that limit, so heavy contention is a real risk.

| Command | Expected time (all estimates except training speed) |
|---|---|
| `train`, 3 configs, one at a time | 13 to 14 min each on a quiet slot |
| `export` per arm | 1 to 2 min |
| `eval`, one arm, 160 test cases | 8 to 15 min in total, split with `--shard` into parts under 3 min that can resume |
| `eval --quant f16` | 2 to 3 times the Q4 time, also sharded |
| `bench`, `latency` | 1 to 2 min each |
| `retrieve`, `check-leak`, `compare` | under 20 s |
| `demo` | under 3 min |
| `pytest` | under 1 min |

**Why llama.cpp and GGUF:** it has fast AVX2 4-bit kernels, a prefix cache that avoids rereading the system prompt every turn, and grammars built from JSON Schema. It also gives fp16 and Q4 in the same runtime, so the quantization comparison changes one thing only. ONNX Runtime is already installed, but it would need an export step for the cached decoder, and its generation package wants a newer `onnxruntime` than the installed 1.31.1.

**What does not fit on this CPU**

| Spec item | Instead |
|---|---|
| QLoRA on a 1 to 4B model | LoRA on 0.5B in float32. The T4 path is written and labelled as not run |
| fp16 training | float32. This CPU has no AMX or AVX-512 |
| A strong local LLM judge | Rubric checks in code |

## j. Risks and open questions

**Risks**

1. *Shared cores.* Training time swings a lot with other jobs. I will check the load before each training run and record it with the result.
2. *Few training examples.* 400 may not beat a good prompt. The spec accepts an honest negative result, and I will report it.
3. *Synthetic data.* Training and evaluation text both come from me, so scores will look better than real calls would. Separate templates and the leak check reduce this but do not remove it. The deck says so.
4. *Tuning on the test set.* Prompts, thresholds and configs are chosen on dev only. Test runs once per final arm.
5. *A small model on tool chains.* If 0.5B cannot hold the full loop, code can fix the tool order while the model still classifies and extracts. I will ask before making that change.
6. *Over-paging.* Leaning toward paging raises false pages. Both rates are always shown together.
7. *Converter compatibility.* The llama.cpp converter might not accept the installed `transformers`. I would report that, not change versions.

**Questions for the orchestrator**

1. The spec lists a judge score. I recommend rubric checks in code (required facts present, no advice, correct handoff), because a 0.5B judge is not trustworthy and a larger one is slow. Is that acceptable?
2. Are you happy with `search_kb` as a fifth tool for P18 to reuse?
3. Can training runs get a quiet slot? Three runs need about 40 minutes in total. Without one, I would run one config fully and the other two at half the steps.

## k. Build order

1. **M1 Tools:** schemas, tools, validation, safety rules and their tests.
2. **M2 Evaluation first:** cases, scripted caller, metrics, harness, leak check, and the rules-only baseline.
3. **M3 Prompt-only:** install packages, download the model, convert to GGUF, agent loop, grammar, dev results. First real speed numbers, which replace the estimates above.
4. **M4 Retrieval:** policy docs, BM25, dense, hybrid, recall and latency.
5. **M5 LoRA:** data, three configs, pick on dev, then the test comparison.
6. **M6 Quantization:** Q4 against fp16 score and speed.
7. **M7 Serving and demo:** streaming, chunker, latency budget, the 30-call night.
8. **M8 Break it and write up:** injections, error taxonomy, saved outputs.
9. **M9 Deck, README, PR.**

I will message the orchestrator after M3 if the measured speeds break this plan.
