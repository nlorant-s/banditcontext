# Context-management bandit

A linear-UCB controller that decides, as a conversation grows, whether to keep, delete or
rewrite chunks of it. It learns from recorded LongMemEval chats by supervised regression,
then runs online as a bandit. The design, its checks and the build progress are in
[docs/design.md](docs/design.md); this file covers running the code.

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

## Status

Checked against the real file and weights on Dec 29, 2026:

- The file is `longmemeval_s_cleaned.json`, sha256 `d6f21ea9…c3a442`. All 500 chats load, and
  every prompt equals the benchmark's construction. The measured counts are in the design
  doc under [Data report results](docs/design.md#data-report-results).
- The Qwen encoder reproduces the model card's example scores to 6e-7.
- Embedding every distinct chunk takes about 7 hours on an Apple-silicon GPU (40 M tokens at
  about 1,500 tokens a second). `ctxbandit embed` saves every 10 minutes and resumes.

Not checked yet: the Mistral client has not made a live call. Mistral's docs list
`reasoning_effort` values from `none` to `max` but do not say which this model accepts, or
whether reasoning counts against `max_tokens`. Run `ctxbandit api-check` before the pilot.
