# Context-management bandit

A linear-UCB controller that decides, as a conversation grows, whether to keep, delete or
rewrite chunks of it. It learns from recorded LongMemEval chats by supervised regression,
then runs online as a bandit. This repository implements the Dec 29, 2026 design doc,
[docs/design.md](docs/design.md).

## Setup

```bash
uv pip install --python .venv/bin/python -e ".[dev,plots,encoder]"
```

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python -m ctxbandit.cli demo
```

`demo` runs every build step on synthetic data with mock clients and a hash encoder. It
needs no network, and it tests the plumbing, not the science.

## Running the experiment

The real run needs three things this repository does not hold: `longmemeval_s_cleaned.json`
(from the `xiaowu0162/longmemeval-cleaned` dataset on Hugging Face, 277 MB), the
`Qwen/Qwen3-Embedding-0.6B` weights, and `MISTRAL_API_KEY` in the environment. Keep the
dataset in a folder of its own and pass it with `--data`; it is untrusted input, so run
Python in isolated mode:

```bash
.venv/bin/python -I -m ctxbandit.cli --data datasets/longmemeval/longmemeval_s_cleaned.json data-report
```

One command per build step. Each writes a report under `runs/`; stop and read it before the
next step. A command exits with status 2 when its check fails or it reaches a stop-and-ask.

| Step | Command | Calls |
| --- | --- | --- |
| Data report and splits | `ctxbandit data-report` | none (tokenizer only) |
| Embeddings and embedding report | `ctxbandit embed` | none (local encoder) |
| API check: which reasoning settings the model accepts | `ctxbandit api-check [--full]` | 3 short calls; `--full` adds one full chat the pilot reuses |
| Pilot check, reader check, cost projection | `ctxbandit pilot` | pilot labels and extras |
| Record the judge hand check | `ctxbandit pilot --judge-matches N` | none (cached) |
| Training labels, filler check, label report, environment plots | `ctxbandit labels --approved` | at most 1,500 + 270 |
| Model check | `ctxbandit model-check` | none |
| Replay check; freezes λ, β and the config | `ctxbandit replay` | none |
| Online runs and baselines, always noop first | `ctxbandit online` | the online budget |
| Forgetting analysis | `ctxbandit forgetting` | none |

A step does not start until the check before it has passed: `labels` needs a passed pilot and
`--approved`, `model-check` needs a label report with no stop-and-ask, `replay` needs a passed
model check, and `online` needs the frozen config. `--override` starts a step anyway, for use
after a stop was reported and decided.

Every reader, judge and editor call goes through a disk cache (`runs/cache`), so a stopped
run resumes and later steps recompute earlier labels for free. An API error is retried three
times and then stops the run; it is never scored 0. `ctxbandit online` refuses to run until
`runs/frozen.yaml` exists, so no reader call touches an online chat before λ and β are frozen.

## Layout

| Module | Responsibility |
| --- | --- |
| `ctxbandit/data/lme.py` | Load chats, build chunks, make splits, the shared-session rule |
| `ctxbandit/data/gold.py` | Gold answers, evidence flags, raw session ids, question types |
| `ctxbandit/data/render.py` | Reader prompt, deletion and edit rendering |
| `ctxbandit/clients/` | Mistral client, disk cache, call log, reader/judge/editor, mocks |
| `ctxbandit/reward/train.py` | Counterfactual chats, gold-judged answer changes, λS offset |
| `ctxbandit/reward/online.py` | Agreement judging, triggered counterfactuals, online rows |
| `ctxbandit/features/encoder.py` | Embedding, mean, PCA, normalization, token counts, similarity |
| `ctxbandit/models/gp.py` | The linear model: arm covariance, fitting, chat-by-chat updates |
| `ctxbandit/policy/` | Shared draws, the action rule, the sampling pool |
| `ctxbandit/log/` | Writers for every level of the logging table |
| `ctxbandit/eval/` | Cross-validation, replay, bootstrap, baselines, pilot, online runs, scoring |
| `ctxbandit/analysis/forgetting.py` | Measures, environment plots, controller comparisons |
| `ctxbandit/pipeline.py`, `ctxbandit/cli.py` | The build steps and one command for each |
| `ctxbandit/synth.py` | A synthetic dataset in LongMemEval's format, for tests and `demo` |

`data/gold.py` is imported only by training labels, evaluation and analysis. Two tests hold
that line: a static check of imports, and an online chat run in a process where the module
cannot load.

## Choices where the design doc is silent

These were needed to write the code. None changes the reward, the splits or the checks.

- **Session numbers.** After a deletion, sessions keep their original numbers. Renumbering
  would make a counterfactual prompt differ from the original at every later header.
- **Unchanged chunks.** They print their original turns, so an unchanged chat renders to
  exactly the benchmark's prompt. Merged messages are used for embedding and editing only.
  Consecutive same-role turns are merged with a blank line.
- **One-sided chunks.** The embedded text and the editor prompt print only the side that
  exists, and the editor's format sentence names only that line.
- **Output caps.** The judge and editor reason, so the API cap leaves room for it (2,000
  tokens). The "first 10 words" test applies to the visible output. The editor's visible cap
  is enforced by the rule that a valid edit is strictly shorter than the original.
- **Identical answers.** Two identical answer strings agree without a judge call.
- **Cross-validation.** A fold's training rows exclude sessions in its held-out chats and
  sessions in online chats, so each fold trains on what the final model could.
- **PCA.** Fitted on the distinct chunk texts of the training-side chats.
- **Assumed-zero edit rows.** No edit was made, so their realized saving is NaN. Replay uses
  the predicted saving for every edit, as the doc says.
- **Noise at its bound.** Reported when the fitted σ is within 1% of its lower bound.
- **Repeats with caching off.** Each repeat is a fresh call under its own cache entry, so
  the pilot still resumes.
- **Abstention.** Identified by the `_abs` suffix, as the doc says. The benchmark's judge
  script uses a substring test; the data report counts both.

`impl.pilot.agreement_noise_row` (on; added to the design doc's pilot table on Dec 29, 2026)
adds one report-only pilot row: how often the agreement judge says "no" for two answers to the
same unedited chat. It costs about 90 short judge calls and no reader calls.

## Checks changed from the design doc

- **Pilot, "Filler, edit" row.** It edits a random sample of 25 filler chunks per pilot chat
  (about 750 editor calls), not every filler chunk (about 7,400). The policy edits a chunk
  only where it predicts that deleting is risky, so "all filler edited at once" is a state it
  does not produce. The compression ratio and the editor's failure rate are measured on the
  sample. Set `impl.pilot.filler_edit_sample: null` for the doc's version. Decided Dec 29, 2026.

## Where the released file differs from the design doc

- **Session order.** The doc keeps sessions "in dataset order, which is sorted by timestamp".
  The file is sorted by day but not by time within the day in 211 chats (every
  temporal-reasoning and knowledge-update chat). The loader sorts sessions by their date
  string, as LongMemEval's `run_generation.py` does before numbering them, so an unchanged
  chat renders to the benchmark's prompt. Decided Dec 29, 2026.
- **Sessions after the question.** 1,475 sessions in 76 chats are dated after the question
  date, 75 of them evidence sessions. They are kept; the benchmark does not filter them.
- **Repeats inside a chat.** 13 chats hold the same session twice.

## Not verified here

- The Mistral client has not made a live call. Mistral's docs list `reasoning_effort` values
  from `none` to `max` but do not say which this model accepts, or whether reasoning counts
  against `max_tokens`. `ctxbandit api-check` settles both before the pilot.

## Verified against the real file and weights (Dec 29, 2026)

- Every one of the 500 prompts equals the benchmark's construction (sort by date, number
  from 1, `role: content` turns).
- The loader read all 500 released chats: 470 answerable and 30 abstention, 124,334 chunks,
  96,059 distinct texts. The file was `longmemeval_s_cleaned.json`, sha256 `d6f21ea9…c3a442`.
- The Qwen encoder reproduces the model card's example scores to 6e-7. It must load in
  float32: transformers keeps the checkpoint's bfloat16 by default, which moves those scores
  by 2e-3 and makes an embedding depend on the rest of its batch.
- Embedding every distinct chunk takes about 7 hours on an Apple-silicon GPU (40 M tokens at
  about 1,500 tokens a second). `ctxbandit embed` saves every 10 minutes and resumes.
