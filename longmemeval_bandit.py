"""LongMemEval replay environment for context-editing controllers.

The recorded conversation is replayed turn by turn; after every exchange (a user turn plus the
recorded reply) the controller pulls one arm on the context. The frontier model is never called
while editing, so learning costs nothing beyond the arms themselves (edit) and whatever feedback
the controller buys in update(). It is called once per instance, in a separate phase, to answer
the question on the final edited context.

Setup:
    pip install -r requirements.txt
    export GEMINI_API_KEY=...          # needed for `answer`, the edit arm and judged controllers
    wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

Phase 1, replay (free for null/delete):
    python longmemeval_bandit.py replay longmemeval_s_cleaned.json vanilla --limit 60 --run-id exp01
    python longmemeval_bandit.py replay longmemeval_s_cleaned.json random  --limit 60 --run-id exp01
    # smaller haystacks: evidence sessions plus 8 sampled distractor sessions
    python longmemeval_bandit.py replay longmemeval_s_cleaned.json random --limit 60 --distractors 8

Judged replay (one judge call per non-null action; needs GEMINI_API_KEY and a projector from
`activations.py fit`). `cosine` is a cheap stochastic logging policy that collects warm-start data
for the GP bandit, with the reward bought from judge.py:
    python longmemeval_bandit.py replay longmemeval_s_cleaned.json cosine --limit 60 \
        --distractors 8 --projector runs/proj_qwen3-0.6b_L16_d32.npz --run-id exp01
    python judge.py audit runs/cosine/exp01     # judge vs. answer key, suggested --reward-scale

Phase 2, answer (one frontier call per instance):
    python longmemeval_bandit.py answer runs/random/exp01 --workers 8

Both phases resume: rerun the same command and finished instances are skipped.

Each run directory runs/<controller>/<run_id>/ holds:
    config.json        models, arms, seed and data settings
    steps.jsonl        one row per controller step (arm, target, token deltas, evidence hit;
                       judged controllers add propensity, harm, reward and the GP input x)
    contexts.jsonl     final edited context and per-instance statistics
    transcript.txt     the controller's decisions, human-readable
    hypotheses.jsonl   final answers (written by `answer`)

Score with:
    python score.py longmemeval_s_cleaned.json runs/random/exp01 runs/vanilla/exp01

QUESTION ORACLE (on by default; disable with --no-question-oracle):
    With the oracle on, replay() gives the controller the instance's final question before the
    first exchange (Controller.begin), so it can edit the context knowing what will be asked.
    A live chat has no such knowledge: the question does not exist yet while the context is being
    edited. Runs with the oracle measure question-aware pruning (closer to retrieval) and should
    be compared with a question-aware baseline, not only vanilla/random; their token savings are
    not live-chat savings. With --no-question-oracle, begin() receives None instead and the run
    measures online, question-blind context management. The setting is saved in config.json, so
    the two kinds of run cannot be mixed under one --run-id.
"""

import argparse
import json
import math
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import backoff

# (model id, thinking level)
CONTROLLED = ("gemini-3.8-flash", "medium")  # the frontier model whose context is being managed
EDITOR = ("gemini-3.8-flash", "low")         # rewrites a turn when the edit arm is pulled

EDIT_PROMPT = (
    "Rewrite this chat message as briefly as possible, keeping every fact, name, "
    "date and number. Output only the rewritten message.\n\n"
)
LME_FIELDS = {"question_id", "question", "question_date", "haystack_dates", "haystack_sessions"}

_client, _client_lock = None, threading.Lock()


def client():
    """Created on first use, so a null/delete replay needs neither the SDK nor an API key."""
    global _client
    with _client_lock:
        if _client is None:
            from google import genai
            _client = genai.Client()
    return _client


@backoff.on_exception(backoff.expo, Exception, max_tries=5)
def llm(contents, model):
    """contents: list of (role, [text, ...]). Returns (text, prompt token count).

    An empty reply raises, so it is retried and never recorded as an answer.
    """
    from google.genai import types
    model_id, thinking_level = model
    response = client().models.generate_content(
        model=model_id,
        contents=[
            types.Content(role=role, parts=[types.Part(text=text) for text in texts])
            for role, texts in contents
        ],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level)
        ),
    )
    if not response.text:
        raise RuntimeError(f"{model_id} returned no text")
    return response.text, getattr(response.usage_metadata, "prompt_token_count", None)


# --- context -----------------------------------------------------------------------------
# A turn is {"role", "text", "date", "session", "evidence", "edited"}. The session date is
# metadata, not text, so deleting a session's first turn cannot erase the date of the rest.

def render(turns, question=None):
    """Context -> API contents. Adds a date header per surviving session and merges
    consecutive same-role turns, which deletions create."""
    contents, session = [], None

    def add(role, text):
        if contents and contents[-1][0] == role:
            contents[-1][1].append(text)
        else:
            contents.append((role, [text]))

    for turn in turns:
        if turn["session"] != session:
            session = turn["session"]
            add("user", f"[New session, {turn['date']}]")
        add(turn["role"], turn["text"])
    if question:
        add("user", question)
    return contents


def tokens(turns, question=None):
    """Estimated input tokens (chars / 4). `answer` records the real count of the final call."""
    return math.ceil(sum(len(text) for _, texts in render(turns, question) for text in texts) / 4)


def oracle_question(instance):
    """The question as shown to the controller when the question oracle is on: the bare
    question, without the date header that final_question() adds for the frontier model."""
    return instance["question"]


def final_question(instance):
    return f"[Current date: {instance['question_date']}]\n{instance['question']}"


def exchanges(instance, distractors, rng):
    """The recorded haystack as a list of exchanges; each is a user turn plus the replies to it.

    With distractors=K, only the evidence sessions and K sampled other sessions are kept.
    """
    sessions, dates = instance["haystack_sessions"], instance["haystack_dates"]
    keep = range(len(sessions))
    if distractors is not None:
        ids = instance.get("haystack_session_ids") or list(keep)
        evidence_ids = set(instance.get("answer_session_ids") or [])
        other = [k for k in keep if ids[k] not in evidence_ids]
        sampled = set(rng.sample(other, min(distractors, len(other))))
        keep = [k for k in keep if ids[k] in evidence_ids or k in sampled]
    out = []
    for k in keep:
        for n, turn in enumerate(sessions[k]):
            role = "user" if turn["role"] == "user" else "model"
            if role == "user" or n == 0:
                out.append([])
            out[-1].append({
                "role": role, "text": turn["content"], "date": dates[k], "session": k,
                "evidence": bool(turn.get("has_answer")), "edited": False,
            })
    return out


# --- arms: each takes the context and the index of the selected turn ----------------------
def null(turns, i):
    pass


def delete(turns, i):
    del turns[i]


def edit(turns, i):
    text, _ = llm([("user", [EDIT_PROMPT + turns[i]["text"]])], EDITOR)
    turns[i]["text"], turns[i]["edited"] = text, True


ARMS = {"null": null, "delete": delete, "edit": edit}


# --- controllers --------------------------------------------------------------------------
class Controller:
    """One instance lives for the whole run, so a learned policy keeps its state across
    conversations. Subclass this for the GP bandit."""

    def __init__(self, arms, args=None):
        """args: the replay command line, for controllers that take settings from it."""
        self.arms = arms

    @classmethod
    def settings(cls, args):
        """Settings that change what a run means. Saved in config.json, so runs that differ in
        them cannot share a --run-id."""
        return {}

    def begin(self, question_id, question):
        """Called once before each instance is replayed. `question` is the final question
        (oracle_question) when the question oracle is on, else None. ORACLE: see module docstring."""

    def act(self, turns, t, T, rng):
        """Called after exchange t of T - 1 (the T-th frontier call is the final question).
        Return (arm name, turn index); the index is None for null."""
        return "null", None

    def update(self, row):
        """Called after the arm is applied, with the steps.jsonl row: delta_tokens,
        remaining_calls, token_saving = delta_tokens * (T - t), target text before/after.
        Buy feedback here (e.g. one judge call per non-null action) and learn from it.
        May return a dict of extra fields to log with the step."""


class Vanilla(Controller):
    pass


class Random(Controller):
    def act(self, turns, t, T, rng):
        arm = rng.choice(self.arms)
        return (arm, None) if arm == "null" else (arm, rng.randrange(len(turns)))


class Judged(Controller):
    """Base for controllers that learn from judge.py: a subclass chooses the action in policy()
    and this class buys its reward.

    act() keeps what update() will need in self.pending: the chosen turn's GP input row, its
    date, and its nearest other turns (looked up before the arm changes the context). update()
    asks the judge to compare the turn as it was (text_before: the counterfactual null) with the
    result, and appends (x, arm, r) to self.data, where r = token_saving / scale - lam * harm
    and null is 0 by definition. A repeated edit is judged against the previous version, because
    that is what text_before holds, so harm adds up per step.

    row["evidence"] is the answer key. It is copied to self.audit next to the judge's harm and
    read nowhere else; it never reaches the judge, the reward or self.data.
    """

    def __init__(self, arms, args):
        super().__init__(arms)
        from activations import load_featurizer
        from judge import JUDGE, Judge
        if not args.projector:
            raise SystemExit(f"{args.controller} needs --projector (see `activations.py fit`)")
        if JUDGE[0] == EDITOR[0]:
            raise SystemExit("judge.JUDGE must be a different model from EDITOR")
        self.oracle = args.question_oracle
        self.featurize = load_featurizer(args.projector, oracle=self.oracle)
        self.judge = Judge(args.judge_cache)
        if args.reward_scale is not None and not args.reward_scale > 0:
            raise SystemExit("--reward-scale must be positive")
        if not args.reward_lambda >= 0:
            raise SystemExit("--reward-lambda must not be negative")
        self.scale, self.lam = args.reward_scale, args.reward_lambda
        self.question = self.pending = None
        self.data = []   # (x, arm, r): the GP's training set
        self.audit = []  # (harm, evidence): judge vs. answer key, for validation only

    @classmethod
    def settings(cls, args):
        from judge import HARM, JUDGE, NEIGHBOURS
        return {"projector": args.projector, "judge": JUDGE, "harm_levels": HARM,
                "judge_neighbours": NEIGHBOURS, "reward_scale": args.reward_scale,
                "reward_lambda": args.reward_lambda}

    def begin(self, question_id, question):
        self.question = question  # None with the oracle off: the judge then uses its blind prompt
        self.featurize.begin(question)

    def policy(self, X, turns, t, T, rng):
        """Return (arm, turn index or None, probability of having chosen exactly this)."""
        raise NotImplementedError

    def act(self, turns, t, T, rng):
        from judge import neighbours
        X = self.featurize(turns, t, T)
        arm, i, propensity = self.policy(X, turns, t, T, rng)
        self.pending = {"propensity": propensity}
        if arm != "null":
            self.pending.update(
                x=X[i], date=turns[i]["date"],
                others=[{key: turns[j][key] for key in ("role", "date", "text")}
                        for j in neighbours(self.featurize, turns, i)],
            )
        return arm, i

    def update(self, row):
        from judge import reward
        pending, self.pending = self.pending, None
        if row["arm"] == "null":
            return {"propensity": pending["propensity"], "reward": 0.0}
        verdict = self.judge(
            before={"role": row["role"], "date": pending["date"], "text": row["text_before"]},
            after=row["text_after"],  # None for a delete
            others=pending["others"], question=self.question,
        )
        harm, r = verdict["harm"], None
        if harm is not None:
            self.audit.append((harm, row["evidence"]))  # the answer key's only use
            if self.scale is not None:
                r = reward(row["token_saving"], harm, self.scale, self.lam)
                self.data.append((pending["x"], row["arm"], r))
        return {"propensity": pending["propensity"], "harm": harm, "reward": r,
                "judge_reason": verdict["reason"],
                "x": [round(float(v), 4) for v in pending["x"]]}


class CosineLogger(Judged):
    """Cheap stochastic policy that collects judged warm-start data (arms null and delete).

    With probability --log-null it does nothing. Otherwise it deletes one turn, drawn from
    softmax(-cos_z / --log-temperature) mixed with a uniform share --log-epsilon: turns that
    match the question least go first, and every turn keeps a known, non-zero probability,
    which off-policy evaluation needs. With the question oracle off there is no cosine to rank
    by and the turn is drawn uniformly. It learns nothing; the judged rewards go to steps.jsonl
    (read them back with judge.load_judged).
    """

    def __init__(self, arms, args):
        if set(arms) != {"null", "delete"}:
            raise SystemExit("cosine supports exactly --arms null,delete")
        if not 0 <= args.log_null <= 1:
            raise SystemExit("--log-null is a probability: it must be between 0 and 1")
        if not 0 <= args.log_epsilon <= 1:
            raise SystemExit("--log-epsilon is a share: it must be between 0 and 1")
        if not args.log_temperature > 0:
            raise SystemExit("--log-temperature must be positive")
        super().__init__(arms, args)
        self.p_null, self.temperature, self.epsilon = (
            args.log_null, args.log_temperature, args.log_epsilon)
        names = self.featurize.feature_names
        self.cos_z = names.index("cos_z") if "cos_z" in names else None

    @classmethod
    def settings(cls, args):
        return {**super().settings(args), "log_null": args.log_null,
                "log_temperature": args.log_temperature, "log_epsilon": args.log_epsilon}

    def policy(self, X, turns, t, T, rng):
        if rng.random() < self.p_null:
            return "null", None, self.p_null
        n = len(turns)
        p = [1 / n] * n
        if self.cos_z is not None:
            score = [-float(z) / self.temperature for z in X[:, self.cos_z]]
            top = max(score)
            weight = [math.exp(s - top) for s in score]
            total = sum(weight)
            p = [(1 - self.epsilon) * w / total + self.epsilon / n for w in weight]
        i = rng.choices(range(n), weights=p)[0]
        return "delete", i, (1 - self.p_null) * p[i]


CONTROLLERS = {"vanilla": Vanilla, "random": Random, "cosine": CosineLogger}


# --- phase 1: replay ----------------------------------------------------------------------
def replay(instance, controller, args, log_step, log):
    qid = instance["question_id"]
    rng = random.Random(f"{args.seed}:{qid}")  # per instance: independent of order and --limit
    conversation = exchanges(instance, args.distractors, rng)
    question = final_question(instance)
    T = len(conversation) + 1  # frontier calls a live chat would make: one per exchange + the question
    # ORACLE: the controller sees the final question before any edit only if --question-oracle.
    controller.begin(qid, oracle_question(instance) if args.question_oracle else None)
    turns, unedited = [], []
    k = k_unedited = 0         # total input tokens over those T calls, with and without editing
    log(f"\n{'=' * 80}\n{qid}  ({len(conversation)} exchanges)"
        f"{', question oracle ON' if args.question_oracle else ''}\n{'=' * 80}\n")
    for t, exchange in enumerate(conversation, 1):
        users = [turn for turn in exchange if turn["role"] == "user"]
        k += tokens(turns + users)          # what the frontier call at exchange t would have read
        k_unedited += tokens(unedited + users)
        turns.extend(dict(turn) for turn in exchange)
        unedited.extend(exchange)
        before = tokens(turns)
        arm, i = controller.act(turns, t, T, rng)
        target = None if i is None else dict(turns[i])
        ARMS[arm](turns, i)
        delta = before - tokens(turns)
        row = {
            "question_id": qid, "t": t, "T": T, "arm": arm, "turn": i,
            "role": target and target["role"], "evidence": bool(target and target["evidence"]),
            "delta_tokens": delta, "remaining_calls": T - t, "token_saving": delta * (T - t),
            "context_turns": len(turns), "context_tokens": before - delta,
            "text_before": target and target["text"],
            "text_after": turns[i]["text"] if arm == "edit" else None,
        }
        row.update(controller.update(row) or {})
        log_step(row)
        if target:
            log(
                f"t={t}/{T - 1} {arm} turn {i} ({target['role']}"
                f"{', EVIDENCE' if target['evidence'] else ''}) {delta:+d} tok saved"
                f"{', harm ' + str(row['harm']) if 'harm' in row else ''}\n"
                f"    before: {target['text'][:200]!r}\n"
                + (f"    after:  {turns[i]['text'][:200]!r}\n" if arm == "edit" else "")
            )
    k += tokens(turns, question)
    k_unedited += tokens(unedited, question)
    evidence = [turn for turn in turns if turn["evidence"]]
    return {
        "question_id": qid, "question_type": instance.get("question_type"), "question": question,
        "exchanges": len(conversation),
        "context_tokens": tokens(turns, question), "unedited_tokens": tokens(unedited, question),
        "k_tokens": k, "k_unedited_tokens": k_unedited,
        "evidence_total": sum(turn["evidence"] for turn in unedited),
        "evidence_kept": len(evidence), "evidence_edited": sum(turn["edited"] for turn in evidence),
        "turns": turns,
    }


def select(data, limit, stratify, seed):
    """First `limit` instances, or a seeded round-robin over question types."""
    if limit is None or not stratify:
        return data[:limit]
    rng, groups = random.Random(seed), {}
    for instance in data:
        groups.setdefault(instance.get("question_type"), []).append(instance)
    for group in groups.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < limit and any(groups.values()):
        for key in sorted(groups, key=str):
            if groups[key] and len(picked) < limit:
                picked.append(groups[key].pop())
    return picked


def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["question_id"] for line in f if line.strip()}


def write_row(file, row):
    file.write(json.dumps(row) + "\n")
    file.flush()


def run_replay(args):
    with open(args.data) as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise SystemExit("DATA must contain a non-empty LongMemEval JSON array")
    missing = LME_FIELDS - data[0].keys()
    if missing:
        raise SystemExit(f"not a LongMemEval file, missing fields: {missing}")
    arms = args.arms.split(",")
    if set(arms) - ARMS.keys():
        raise SystemExit(f"unknown arms {set(arms) - ARMS.keys()}; choose from {', '.join(ARMS)}")
    data = select(data, args.limit, not args.no_stratify, args.seed)
    out_dir = os.path.join("runs", args.controller, args.run_id)
    os.makedirs(out_dir, exist_ok=True)
    config = {
        "controller": args.controller, "arms": arms, "seed": args.seed, "data": args.data,
        "limit": args.limit, "stratify": not args.no_stratify, "distractors": args.distractors,
        "controlled": CONTROLLED, "editor": EDITOR, "question_oracle": args.question_oracle,
        **CONTROLLERS[args.controller].settings(args),
    }
    config_path = f"{out_dir}/config.json"
    if os.path.exists(config_path):
        with open(config_path) as f:
            if json.load(f) != json.loads(json.dumps(config)):
                raise SystemExit(f"{out_dir} holds a run with different settings; pick another --run-id")
    controller = CONTROLLERS[args.controller](arms, args)  # before config.json: it may reject args
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    done = done_ids(f"{out_dir}/contexts.jsonl")
    if done:
        # A learned controller restarts cold here; its state is not checkpointed. Judge verdicts
        # are cached on disk, so an instance that is replayed again is not paid for twice.
        print(f"Resuming: {len(done)} instances already replayed", file=sys.stderr)
    print(f"Writing run outputs to {out_dir}", file=sys.stderr)
    with (
        open(f"{out_dir}/steps.jsonl", "a") as steps,
        open(f"{out_dir}/contexts.jsonl", "a") as contexts,
        open(f"{out_dir}/transcript.txt", "a") as transcript,
    ):
        def log(text):
            transcript.write(text)
            if args.verbose:
                print(text, end="", file=sys.stderr, flush=True)

        for instance in data:
            if instance["question_id"] in done:
                continue
            # Buffer the steps so a crash mid-instance leaves no partial rows behind.
            rows = []
            result = replay(instance, controller, args, rows.append, log)
            for row in rows:
                write_row(steps, row)
            write_row(contexts, result)
            transcript.flush()
            print(
                f"{args.controller}: {result['question_id']} {result['context_tokens']}"
                f"/{result['unedited_tokens']} tok, evidence {result['evidence_kept']}"
                f"/{result['evidence_total']}",
                file=sys.stderr,
            )


# --- phase 2: answer ----------------------------------------------------------------------
def run_answer(args):
    contexts_path, hyp_path = f"{args.run_dir}/contexts.jsonl", f"{args.run_dir}/hypotheses.jsonl"
    if not os.path.exists(contexts_path):
        raise SystemExit(f"{contexts_path} not found; run `replay` first")
    done = done_ids(hyp_path)
    with open(contexts_path) as f:
        todo = [row for row in map(json.loads, f) if row["question_id"] not in done]
    print(f"{len(done)} answered, {len(todo)} to go", file=sys.stderr)
    lock, failed = threading.Lock(), []

    with open(hyp_path, "a") as hyps:
        def answer(row):
            try:
                text, prompt_tokens = llm(render(row["turns"], row["question"]), CONTROLLED)
            except Exception as error:  # left unanswered, so rerunning retries it
                failed.append(row["question_id"])
                print(f"FAILED {row['question_id']}: {error}", file=sys.stderr)
                return
            with lock:
                write_row(hyps, {
                    "question_id": row["question_id"], "hypothesis": text,
                    "prompt_tokens": prompt_tokens,
                })
            print(f"{row['question_id']} done ({prompt_tokens} prompt tokens)", file=sys.stderr)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(answer, todo))
    if failed:
        raise SystemExit(f"{len(failed)} instances failed; rerun the same command to retry them")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    phases = parser.add_subparsers(dest="phase", required=True)
    p = phases.add_parser("replay", help="replay conversations and let the controller edit")
    p.add_argument("data")
    p.add_argument("controller", choices=CONTROLLERS)
    p.add_argument("--limit", type=int, help="number of instances")
    p.add_argument("--no-stratify", action="store_true", help="take the first LIMIT instances")
    p.add_argument("--distractors", type=int, help="keep evidence sessions plus this many others")
    p.add_argument("--arms", default="null,delete", help="comma-separated; edit costs one call per pull")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--verbose", action="store_true", help="echo decisions to stderr")
    p.add_argument("--question-oracle", action=argparse.BooleanOptionalAction, default=True,
                   help="give the controller the final question before editing (not available in "
                        "a live chat; see QUESTION ORACLE in the module docstring)")
    g = p.add_argument_group("judged controllers (cosine)")
    g.add_argument("--projector", help="projector .npz from `activations.py fit`")
    g.add_argument("--judge-cache", default="runs/judge_cache.jsonl",
                   help="verdicts are reused from here across runs")
    g.add_argument("--reward-scale", type=float,
                   help="token_saving that counts as reward 1; unset: log harm and token_saving "
                        "only and choose the scale later (`judge.py audit` suggests one)")
    g.add_argument("--reward-lambda", type=float, default=1.0, help="reward lost per unit of harm")
    g.add_argument("--log-null", type=float, default=0.5, help="cosine: probability of doing nothing")
    g.add_argument("--log-temperature", type=float, default=1.0,
                   help="cosine: softmax temperature over -cos_z; higher is closer to uniform")
    g.add_argument("--log-epsilon", type=float, default=0.2, help="cosine: uniform share of the draw")
    p = phases.add_parser("answer", help="answer each question on its final context")
    p.add_argument("run_dir")
    p.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "replay":
        if args.limit is not None and args.limit <= 0:
            raise SystemExit("--limit must be positive")
        if not args.run_id or args.run_id in {".", ".."} or "/" in args.run_id or os.sep in args.run_id:
            raise SystemExit("--run-id must be a directory name without path separators")
        run_replay(args)
    else:
        run_answer(args)