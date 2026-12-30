# Context-management bandit: design doc

Dec 29, 2026 · @Niko · replaces the Dec 25 version · updated the same day after the data report

## Summary

The controller manages a conversation as it grows. At each step it scores a small random sample of the chunks in context and chooses noop, delete or edit for each. It learns from recorded LongMemEval chats by supervised regression, then runs online as a linear UCB bandit.

| Choice | Design |
| --- | --- |
| What is acted on | At each step, a 5% random sample of the unchanged chunks in context, the newest included |
| Actions | noop, delete, edit. The model learns delete and edit; noop is fixed at 0 |
| Reward | One-step TD error against the null policy: the token saving plus the answer change, with the question asked at the end of the chat |
| Model | Linear GP (Bayesian linear regression) over (arm, chunk embedding) |
| Action rule | Take the best arm if its upper bound on the TD error is above 0; otherwise noop |
| Training data | Recorded chats; reader calls only for evidence chunks. Gold answers and evidence flags are used here and nowhere online |
| Online | 200 held-out chats; rewards arrive when each chat ends and use no gold answers or evidence flags |
| Forgetting | Retention compared with need, following Anderson and Schooler, from the logs of the same run |

| Question in the paper | Answered by |
| --- | --- |
| Beats null, random and sliding window on the token–accuracy trade-off? | Online run, with a longest-first baseline added |
| Cheaper in black-box calls and training? | This run reports the call counts; the comparison with an existing method comes after the MVP and can reuse the logs |
| Forgets adaptively? | Retention against need across chunks, in this run. Recency and frequency effects are reported, with limits stated below |
| Generalizes across model families? | After the MVP |

### What changed since Dec 25

- Labels compare full chats, not prefixes, so every evidence chunk gets a label.
- Online rewards no longer read gold answers or evidence flags.
- Earlier chunks are sampled for evaluation, and the forgetting analysis is part of this run.
- The model is linear only; Matérn 5/2 moves to "After the MVP".
- Reader, judge and editor are Mistral 5 Nano; the encoder is Qwen3-Embedding-0.6B.
- The 20% stop is retired. The checkpoints have plain names, and "answer change" replaces the symbol g.
- A logging section lists what every run records.

### What changed after the data report

- Sessions are sorted by timestamp when a chat is loaded. The released file is sorted by day only, and the benchmark sorts before it builds its prompt.
- The pilot's "Filler, edit" row edits a sample of 25 filler chunks per chat, not all of them.
- Estimates are replaced by measured counts, listed under "Data report results".
- The encoder is loaded in float32.
- A step does not start until the check before it has passed, and the label run needs an explicit approval.
- The pilot gains an agreement row, the only check on the judge that the online reward depends on.

## Definitions

| Term | Definition |
| --- | --- |
| Chunk | One user message plus the assistant reply that follows it. The Dec 25 version called it a pair |
| Step | The arrival of one chunk |
| noop | Keep the chunk unchanged |
| delete | Remove the whole chunk |
| edit | Replace the chunk with a shorter rewrite from the editor |
| Reader | The black-box model that answers questions |
| Encoder | A separate open-weights model that embeds chunks |
| Evidence chunk | A chunk containing a turn that LongMemEval flags as evidence for the chat's question |
| Filler chunk | Any other chunk |
| Usable chat | An answerable chat whose question the reader answers correctly on the full original chat |
| Unedited answer | The reader's answer on the full original chat |
| Answer change | 0 if the answer survives an action, −1 if it flips |
| Row | One observation of the answer change for one (chunk, arm) |
| Replay | Running the policy over recorded training chats with stored labels and no new calls |

The policy sees chunk text only. It never sees questions, answers, evidence flags or session ids, since an id starting `answer_` marks an evidence session. Offline, the training-label code reads gold answers and flags. Online, the reward code reads the question and the reader's answers only. The original chat is always stored next to the edited one.

## Reward

The null policy ∅ always selects noop. V∅(s) is the expected correctness of the answer to the question asked at the end of the chat, if every later action is a noop. Removing tokens pays λS\_a at once, and nothing is discounted. The TD error of action a on chunk j is:

```latex
\delta_j(a) = \lambda S_a + V^{\varnothing}(s^{a}) - V^{\varnothing}(s), \qquad \delta_j(\text{noop}) = 0
```

The recorded chat is a trajectory of the null policy, so both values can be sampled on full chats, with no learned critic:

```latex
r_j(a) = \lambda S_a + y_j(a), \qquad y_j(a) = s(H^{\,j \to a}, q) - s(H, q)
```

- **H** is the full original chat.
- **H^{j→a}** is the full chat with action a applied to chunk j only.
- **y** is the answer change. It depends on which chunk is changed, not on the step at which the decision is made.
- **s** is 1 if the answer passes, otherwise 0. Offline, "passes" means the judge marks it correct against the gold answer. Online, it means the judge says it agrees with the unedited answer.
- **S\_a** is thousands of tokens removed, and **λ** is the value of removing them, in correct answers.

Offline, labels come only from usable chats, so y is 0 or −1. The TD error is positive when an action removes tokens and the answer stays correct, and negative when the action flips a correct answer to wrong. Online the same holds with "unchanged" in place of "correct".

The reward is myopic: it assumes every other action is a noop, including other actions the policy really took.

**λ** is an exchange rate. It must stay below 1 ÷ (mean chat length in thousands of tokens), or deleting the entire chat is worth more than answering correctly. The measured mean is 105,000 tokens, so the bound is 0.0095 and the whole grid sits below it. Its value is set at the replay check from a stated tolerance. Labels do not depend on it.

## Model and action rule

The model predicts the TD error. Its mean has a known part, the token saving, and an unknown part h, the expected answer change:

```latex
f(a, x) = \lambda \hat S_a + h_a(x), \qquad h \sim \mathcal{GP}(m_a, k)
```

```latex
a^{*} = \arg\max_{a \in \{\text{del},\,\text{edit}\}} U_a, \qquad U_a = \lambda \hat S_a + \mu_a(x) + \beta\sigma_a(x)
```

- Take a\* if U is strictly above 0; otherwise noop. If the two arms tie, take edit.
- Ŝ is the saving known when the decision is made: the chunk's length for delete, and the chunk's length times (1 − r̄) for edit, where r̄ is one measured compression ratio.
- μ and σ are the posterior mean and standard deviation of h. The code conditions on y = r − λS.
- −μ for delete is the controller's estimated need for the chunk.

The rule keeps a chunk when its estimated need, times one answer, is worth more than λ times its tokens. This is the rule in Anderson and Schooler: stop considering a memory when its cost exceeds need probability times gain.

The offset is needed. Deleting a chunk rarely makes an answer better, so without it only the exploration bonus would trigger actions.

## Data and labels

Use the [cleaned LongMemEval\_S release](https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/README.md) as it is: 500 chats with one question each. The recorded assistant replies stand in for the reader's, so no conversation is regenerated.

| Split | Chats | Use |
| --- | --- | --- |
| Training | 300 answerable | Supervised labels, cross-validation and replay |
| Online | 170 answerable + 30 abstention | Online runs and evaluation |

Split by question, stratified by question type. Abstention questions are the 30 whose id ends in `_abs`. The pilot is 30 of the 300 training chats, stratified the same way.

### Chunks

1. Sort the sessions by timestamp: a stable sort on the date string, as LongMemEval's `run_generation.py` does before it numbers them. The released file is sorted by day but not by time within the day in 211 chats, which are all the temporal-reasoning and knowledge-update chats.
2. Within a session, merge consecutive turns from the same role into one message.
3. A chunk is a user message and the assistant message after it. A leading assistant message or a trailing user message forms a chunk with one side empty.
4. Chunks never cross sessions.
5. A chunk is evidence if any of its turns has `has_answer`. If a question has no flagged turns, every chunk in its `answer_session_ids` sessions is evidence.
6. Abstention chats have no evidence chunks.

### Training rows

Every row is unweighted and has noise variance σ².

| Chunk | Rows |
| --- | --- |
| Any chunk of a training chat that is not usable | None |
| Filler chunk of a usable chat | One for delete and one for edit, with answer change 0 and no reader call |
| Evidence chunk of a usable chat | One per arm, with the measured answer change |
| Evidence chunk whose edit failed | The delete row only |

The 300 training chats hold 74,633 chunks, and 61,563 are left after the shared-session rule, so there are at most 123,126 rows. Chats that are not usable and failed evidence edits lower this.

### Training labels

1. Build the chunks and flags.
2. Ask the question against the full original chat. If the answer is wrong, the chat is not usable.
3. For each evidence chunk of a usable chat, ask again on the full chat with that chunk deleted, and again with it edited. Record the answer change for each arm.
4. Give every filler chunk of a usable chat an answer change of 0 for both arms.

Step 4 assumes that deleting or editing filler does not make the answer wrong. The pilot and the filler check test this.

### Shared sessions

Chats share sessions. In LongMemEval's compilation script, half of the filler comes from ShareGPT and UltraChat. The other half comes from the same simulated pool as the evidence sessions, with any flags removed. A session can therefore be evidence in one chat, under an id starting `answer_`, and filler in another, under the bare id. The data report confirms this on the released file: 284 sessions are evidence in one chat and filler in another.

The reader always sees complete chats; sharing only restricts which rows the model may train on. Session ids are compared with the `answer_` prefix stripped.

- Remove a training row if its session also appears in an online chat.
- In cross-validation, remove a fold's training row if its session appears in a held-out chat.
- Keep every copy of a chunk text that appears in several chats.

On the released file the first rule removes 13,070 of the 74,633 training chunks and 62 of the 566 training evidence chunks. The evidence share moves from 0.76% to 0.82%, a factor of 1.08.

### Reader prompt and scoring

- **Models.** Reader, judge and editor are Mistral 5 Nano, pinned to `mistral-5-0-nano`. The id goes in every row, because a change to the preview model would invalidate labels, judgments and edits together.
- **Prompt.** Use the template in LongMemEval's `src/generation/run_generation.py`: full history, natural-language format, the direct-answer variant. Each session is a numbered block with its date and its turns as `role: content`, and sessions are numbered in timestamp order. An unchanged chat renders to exactly the benchmark's prompt. The current date (`question_date`) and the question come last. Every prompt is a full chat.
- **Deleted chunk.** It leaves nothing behind. A session with no chunks left loses its header too.
- **Edited chunk.** It replaces the original in place, under the same session date. An empty side of a chunk is not printed.
- **Settings.** Temperature 0 and the lowest reasoning effort. Mistral's documentation does not say which effort values this model accepts, so `ctxbandit api-check` tries them with one short call each before the pilot. The output cap is 2,000 tokens, raised from the benchmark's 500 because the model always reasons and reasoning may count against the cap.
- **Context limit.** No prompt is cut. The reader's window is 1M tokens, which holds the longest prompt, about 111,000 tokens by the encoder's tokenizer.
- **Gold judging.** Use the prompts in LongMemEval's `evaluate_qa.py`, chosen by question type. An answer is correct if the first 10 words of the judge's visible output contain "yes". The benchmark applies the same test under a 10-token cap. Gold judging is used for training labels and for reported accuracy only.
- **Agreement judging.** One fixed prompt, below, for every chat. It uses no question type, gold answer or abstention id. The same 10-word "yes" test applies. Two identical answers agree without a call.
- **Refusals and empty answers.** They are answers and go to the judge.
- **API errors.** Retry three times with backoff, then stop the run. It resumes from the disk cache. An error is never scored 0.

Questions go on a throwaway copy of the chat and never enter it.

```text
I will give you a question, a reference answer, and a response from a model.
Please answer yes if the response gives the same answer to the question as
the reference answer. Otherwise, answer no. If the two say the same thing in
different words, answer yes. If the response leaves out or changes any part
of the reference answer, answer no.

Question: {question}

Reference Answer: {unedited answer}

Model Response: {answer}

Do the two answers agree? Answer yes or no only.
```

### Edit arm

The editor is Mistral 5 Nano through the API, at temperature 0 and the lowest reasoning effort. Its visible output must be shorter than the original chunk. The validity rule below enforces this, because the API's own cap also has to leave room for the model's reasoning.

```text
Rewrite the exchange below as briefly as possible. Keep every fact, name,
number, date, preference and decision. Add nothing. Reply in the same
format: one line starting "User:" and one line starting "Assistant:".

User: {user}
Assistant: {assistant}
```

- **One-sided chunk.** The prompt shows the one side and asks for that one line only.
- **Valid edit.** The output parses into the same sides as the original, no side is empty and the chunk has strictly fewer tokens than the original.
- **Failed edit.** Anything else. Online, the chunk is kept unchanged, adds no row and leaves the sampling pool.
- **Compression ratio r̄.** Total tokens after ÷ total tokens before, over the valid edits of the sampled filler chunks in the 30 pilot chats and of the training evidence chunks.
- **Savings.** The decision uses the predicted saving Ŝ. Reported tokens and reported rewards use the realized saving.

A new editor model or prompt invalidates the edit labels.

### Calls and budget

A training question with E evidence chunks needs at most 1 + 2E reader calls: one for the full chat, then one per arm for each evidence chunk. Label calls must use the same reader as the online run. E averages 1.89 on the training chats.

| Step | Reader calls |
| --- | --- |
| Training labels | at most 1,500 |
| Pilot extras: repeats, filler checks, redundancy check | at most 150 |
| Filler check on the other 270 training chats | at most 270, very short prompts |
| Main online run: reported answers | 200 |
| Main online run: counterfactuals | about 300, an estimate |
| Baselines: noop, random × 3 seeds, sliding window, longest-first | 1,200 |
| Greedy run with updates | 200, plus about 300 counterfactuals |
| Frozen run | 200 |
| Total | about 4,300 |

- **Counterfactual estimate.** It assumes the answer changes in about 15% of chats, with 10 calls each. The hard limit is 2,000 per learning run. If more than 30% of the first 50 chats trigger, pause and report.
- **Input tokens.** About 0.5 billion reader input tokens at most, roughly $50 at the list price of $0.105 per million on Dec 19, 2026.
- **Judge calls.** About 6,000, all short: one for each answer scored against gold, one agreement call per chat for each run, and one per counterfactual.
- **Editor calls.** About 750 for the pilot's sample of filler chunks and 600 for training evidence, plus whatever the policy edits online. All are one chunk long.

Report two totals. **Controller calls** are the training labels, the online counterfactuals and one unedited answer per online chat. **Evaluation calls** are everything else.

## Features and model

### Chunk embedding

1. Format the chunk as `User: {user}\nAssistant: {assistant}`, with no date, history or instruction prefix.
2. Run Qwen3-Embedding-0.6B and take its own embedding: the final-layer state of the last token, L2-normalized, 1,024 values. Cut a chunk longer than 8,192 tokens to that length, and log how many chunks this cuts; on the released file it cuts 7 distinct chunks. Load the weights in float32. The checkpoint's half precision moves the model card's example scores by 0.002 and makes an embedding depend on the rest of its batch; in float32 the scores match to 6e-7.
3. Subtract the training mean and project with PCA to 32 dimensions, without whitening.
4. L2-normalize, dividing by max(norm, 1e-6). Log the norm first, since chunks near the mean have unstable directions.

Fit the mean and PCA on training chunks only, then freeze them. Compute each distinct embedding once, store the 1,024 values and reuse them.

Using the chunk alone keeps the inputs independent of past actions and of the chunk's age. The cost is that the model cannot see redundancy, context length, age or history.

S\_a and every reported token count use the encoder's tokenizer. The reader's billed input tokens are logged next to them.

### Model

```latex
k\big((x,a),(x',a')\big) = B_{aa'} \, x \cdot x', \qquad
B = \begin{bmatrix} s_d^2 & \eta\, s_d s_e \\ \eta\, s_d s_e & s_e^2 \end{bmatrix}
```

B is the covariance between delete and edit. The posterior is exact and uses a 64×64 matrix (32 features × 2 arms).

| Parameter | Start | Bounds |
| --- | --- | --- |
| Arm scales s\_d, s\_e | 0.05 | 0.001 to 1 |
| Arm correlation η | 0.5 | −0.95 to 0.95 |
| Noise σ | Standard deviation of the training labels | 0.01 to 1 |
| Means m\_d, m\_e | Average of the training labels for that arm | Not fitted |

- **Fit.** Maximize the exact marginal likelihood over s\_d, s\_e, η and σ.
- **Optimizer.** L-BFGS on unconstrained parameters with five starts: the start values, then four random draws within the bounds. Each start runs at most 100 iterations, and the best objective is kept.
- **Noise at its bound.** If the fitted σ lands on its lower bound, stop and report.
- **Online.** Fit once on the training rows. Nothing is refitted online.

## Sampling earlier chunks

At step t, after chunk t arrives, every unchanged chunk in context is drawn independently with probability 0.05, the newest included. Each drawn chunk is scored by the action rule.

- **Shared draws.** The draws are fixed in advance for each (chat, step, chunk) from one seed. Every policy, baseline and replay uses the same draws, so runs differ only in their decisions.
- **One change per chunk.** A chunk that is deleted or edited, or whose edit failed, leaves the pool for the rest of the chat.
- **Repeat draws.** Features do not depend on age and the model does not update inside a chat. A chunk that gets noop will get noop every time it is drawn in that chat. In effect each chunk is decided once, at its first draw.
- **Never drawn.** A chunk that is never drawn stays unchanged. The measured share of chunks drawn at least once is 92.5%.

## Online run

Start from the trained posterior. Process the 200 online chats in one fixed random order. The learning runs, main and greedy with updates, share it.

```python
for chat in online_chats:
    H, pool, changed = [], set(), []
    for t, c in enumerate(chat.chunks):               # step t: chunk t arrives
        H.append(c); pool.add(t)
        for j in sorted(pool):
            if not drawn(chat.id, t, j):              # shared draws, rate 0.05
                continue
            x = embed(H[j])                           # chunk only
            mu, sd = gp.predict(x)                    # [delete, edit]
            ucb = lam * predicted_savings(H[j]) + mu + beta * sd
            a = best_arm(ucb)                         # NOOP unless max > 0; a tie goes to EDIT
            log_decision(chat, t, j, x, mu, sd, ucb, a)
            if a is NOOP:
                continue
            pool.remove(j)                            # one change per chunk
            new = apply(a, H[j])                      # a failed edit returns the chunk unchanged
            if new is not H[j]:
                changed.append((j, x, a, mu))
                H[j] = new

    answer = reader(H, chat.question)                 # reported answer
    record(chat, answer, tokens(H))
    gp.condition(reward_rows(chat, changed, answer))  # rewards arrive now
```

### Online reward

The reward code reads the question, the reader's answers and token counts. It never reads gold answers, evidence flags, session ids, question types or abstention ids, so every online chat is treated alike.

1. Take the unedited answer from the cache. In this experiment it is the always-noop baseline's answer, so that baseline runs first.
2. Ask the agreement judge whether the reported answer agrees with the unedited answer.
3. **If they agree:** every changed chunk adds one row for the arm taken, with answer change 0 and no reader call.
4. **If they differ:** take up to 10 changed chunks, those with the highest estimated need for the arm taken at decision time. For each, ask the question on the original chat with only that chunk changed, and judge the answer against the unedited answer. Each adds one row with answer change 0 or −1.
5. Other changed chunks in a chat that differs add no row and are logged as unprobed. A chat where no probed chunk gives −1 is logged as unexplained.

- **No rows.** Noop decisions, failed edits and chats with no changed chunk add none.
- **Updates.** Update the posterior once per chat, with parameters fixed, by adding to stored sums.
- **Original chat.** Counterfactuals change one chunk of the original chat, not the edited one. Restoring one chunk in the edited chat would hide the harm when two needed chunks are gone.
- **Deployment.** A real deployment would pay one extra full-chat call for each chat it audits this way.

## Checks

Pass each check before starting the next step. Resample whole chats, never individual chunks, for every interval. All intervals are 95% bootstrap intervals.

| Check | What it tests | Pass condition | If it fails |
| --- | --- | --- | --- |
| Pilot check | Labels, editor, judge and settings on 30 training chats | Every row of the pilot table below | Fix the rendering, the evidence flags, the editor prompt or the settings |
| Reader check | Whether the reader answers enough full chats correctly, decided at the pilot | At least 18 of the 30 pilot chats are usable | Stop and ask; a stronger reader is the likely change |
| Model check | 5-fold cross-validation by question | The linear model beats the better of two trivial models | Stop and revisit the embedding |
| Replay check | The policy replayed on held-out usable chats | At the chosen λ and β, mean TD error per chat above 0, above random and above longest-first, each with an interval excluding 0 | Revisit the embedding or the tolerance |

### Pilot check

| Row | How | Pass |
| --- | --- | --- |
| Repeats | Answer each pilot question three times on the original chat, with caching off | At most 5% of repeats differ in correctness from the first answer |
| Filler, delete | For each pilot question, delete every filler chunk at once | Of the questions answered correctly on the original chat, at most one becomes wrong |
| Filler, edit | For each pilot question, edit a fixed random sample of 25 filler chunks at once | Same |
| Evidence | On full chats, delete each evidence chunk of a usable pilot chat | Mean answer change at or below −0.3, with an interval excluding 0 |
| Redundancy | In each usable pilot chat with two or more evidence chunks whose own answer change is 0, delete those chunks together | No threshold; report how many answers flip |
| Editor | All edits made in the pilot | At most 10% fail |
| Judge | Check 50 gold-judged answers by hand | At least 45 match the judge |
| Agreement | Ask the agreement judge whether each repeat agrees with the first answer to the same unchanged chat; identical answers need no call | No threshold; report how often it says no, and how often it does so although the gold judge marks both answers correct |
| Output cap | Every reader and editor response in the pilot | None is cut off by its cap |

Deleting all filler at once tests the cumulative effect, which is what the policy produces. The edit row uses a sample. The policy edits a chunk only where it predicts that deleting is risky, so a chat with all of its filler edited is a state it does not produce. The sample still gives the compression ratio and the editor's failure rate, with about 750 editor calls in place of 7,400. One flip among about 20 questions is an estimate of 0.0002 harm per chunk, with a 95% upper limit near 0.001. That limit is about the saving from deleting an average chunk, so the pilot can catch gross failures only. The filler check on all training chats tightens it.

The reader check is read off the same run: at least 18 of the 30 pilot chats must be usable. The pilot's labels are reused by the label run. The pilot ends with a cost projection and approval for the full label run.

### Label run reports

The label run has no pass condition of its own beyond the filler check.

- **Filler check.** For every usable training chat outside the pilot, delete every filler chunk at once. Report the flips with their 95% upper limit and the harm per chunk it implies. Stop and ask if more than 5% of usable chats flip.
- **Label report.** The number of usable chats; the answer change by question type and by position (first, middle or last evidence chunk); the share of evidence chunks whose answer change is 0.

### Model check

Refit the means, PCA and parameters inside each fold. Test rows are all rows of held-out usable chats.

| Model | Role |
| --- | --- |
| Linear | Candidate |
| Constant mean per arm | Trivial model: the answer change is m\_a plus noise |
| Linear in standardized log token count | Trivial model, no embedding |

- **Predictive density.** Negative log predictive density of a single test row, with variance σ\_post² + σ². This is the only metric with a threshold.
- **Ranking.** AUROC and average precision of −μ\_delete, separating evidence chunks whose answer change for delete is −1 from filler. Report both next to their chance levels: 0.5, and the share of harmful chunks.
- **Ranking by source.** Report the same two numbers against simulated filler only, and within evidence sessions only. The first has a ceiling, since some simulated filler is evidence in another chat.
- **Calibration.** Mean predicted against mean observed answer change in five bins of μ.

The linear model passes if its predictive density beats the better trivial model, with a paired interval excluding 0.

### Replay check

Replay runs the policy over each fold's held-out usable chats, using that fold's model and the shared draws, with no new reader calls. Edits use the predicted saving. A chunk with no edit row is scored as noop if the policy edits it.

1. For each λ in {0.0003, 0.001, 0.002, 0.004, 0.008}, sweep β over {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}. Choose the largest β whose mean TD error per chat is within one standard error of the best. If 10 is chosen, extend the grid and rerun.
2. With each λ at its chosen β, count lost chats. A chat is lost if the policy takes any action whose stored answer change is −1.
3. Choose the largest λ that loses at most 2 chats per 100. If none does, stop and ask.
4. Freeze λ, β and the whole config, and record its hash. No reader call touches an online chat before this point.

Drop any grid λ at or above the bound from the data report. Replay scores each decision with a posterior that never updates, so it will usually penalize a larger β. The rule in step 1 accepts a replay cost of up to one standard error in exchange for exploration.

The replay random policy and the replay longest-first policy are defined as in the online evaluation. Random is averaged over 20 orderings.

Report, with no new calls:

- how often each β acts on filler and on evidence
- the replay cost of the chosen β: its mean TD error minus the best β's, with an interval
- the share of decisions the bonus changes. If it is under 1%, or β is 0, the controller is in effect a greedy bandit
- regret per chat, which needs both arms and so exists only in replay
- tokens removed and chats lost at every grid λ

## Online evaluation

Each decision is made before its reward is seen, so the online run is itself a held-out test. Every run uses the same 200 chats, and every run that samples uses the same draws.

| Run | Definition | What it tests |
| --- | --- | --- |
| Main | The policy with the λ and β from the replay check, updated after each chat | The method |
| Always noop | Full chat | Accuracy with the full chat; also supplies the unedited answers |
| Random | Per chat, take the chunks drawn at least once in a random order and delete them until the tokens removed reach the main run's total. Each deletion takes effect at the chunk's first draw. Three seeds, mean reported | Whether the policy selects better than chance |
| Sliding window | Per chat, delete the oldest chunks until the same total is reached | Whether recency alone is enough |
| Longest-first | Per chat, delete the longest chunks drawn at least once until the same total is reached. Each deletion takes effect at the chunk's first draw | Whether length alone is enough |
| Greedy with updates | β = 0, posterior updated after each chat | Whether exploration paid, against the main run |
| Frozen | β = 0 and no updates | What updating adds, against greedy with updates |

Token savings are matched per chat, to within one chunk. If the replay check chooses β = 0, the main run is the greedy run and the separate greedy run is dropped.

Report for every run:

- end-of-chat accuracy against gold, as a paired difference from each baseline with an interval. Do not claim "no accuracy loss"; with 170 answerable chats the intervals are several points wide
- final tokens, and for runs that follow the draws, tokens in context averaged over steps
- the share of chats whose answer differs from the unedited answer
- the chat reward: λ × thousands of tokens removed, minus 1 if the answer differs from the unedited answer, summed over chats
- controller calls and evaluation calls

Report for the learning runs: chats that triggered counterfactuals, unprobed chunks and unexplained chats. Describe a tie between main, greedy and frozen as no detectable difference, not as a negative result.

Report abstention chats separately, because deleting everything can make abstention look perfect. Gold answers are used here for reporting only.

## Forgetting analysis

Anderson and Schooler measured how the probability that an item is needed depends on how recently and how often it appeared, and showed that human retention has the same form. This analysis asks the matching question of the controller: does what it retains follow what the benchmark needs? It adds no reader calls.

### Measures

All four are fixed on training chats before the online run.

| Measure | Definition |
| --- | --- |
| Need | 1 if the measured answer change for delete is −1, and 0 if it is 0. Where no label was measured, as in every online chat, the evidence flag. Filler is 0 |
| Recency | The number of chunks, and the number of sessions, between the chunk and the question |
| Frequency | The number of other sessions in the chat holding at least one chunk whose similarity to this chunk exceeds τ |
| Retention | Whether the chunk is still in context when the chat ends. Edited chunks count as retained and are also reported separately |

Similarity is the cosine of the stored 1,024-value embeddings. τ is the 99.9th percentile of similarity between chunks from different sessions of the same training chat.

### Environment

After the label run and before the online run, plot need odds against recency and against frequency on the training chats, in log–log form as in Anderson and Schooler's Figures 6 and 7. Repeat on all 470 answerable chats afterwards. Evidence flags are read by this analysis code only.

- **Recency should be flat.** LongMemEval shuffles evidence sessions into random positions, so need should not fall with age. Superseded facts in knowledge-update questions are the exception.
- **Frequency is unknown.** A chunk whose topic recurs across sessions may be more likely to be evidence. The plot decides.

### Controller

From the online logs, for chunks drawn at least once:

1. **Retention by need.** The odds of retention for needed against not-needed chunks, compared with the random run on the same draws. This is the main test, and it can fail.
2. **Estimated need.** Mean estimated need against observed need, in bins.
3. **Frequency.** Retention and estimated need against frequency, next to the environment's curve. This is the second test, and it can also fail, since the model sees only the chunk.
4. **Recency.** Retention against recency, and retention over age. These are reported but are not tests.

### What this cannot show

- **A learned recency effect.** The model has no age input, so its agreement with a flat environment is built in.
- **A retention function.** The shape of retention over age comes from the sampling. A fixed 5% chance per step gives an exponential curve for the chunks any policy deletes; the policy sets only how many are never deleted.
- **Frequency of need.** Each chat has one question, so no chunk is needed twice.

## Logging

Every run writes the records below as it proceeds. Gold answers, gold verdicts, evidence flags, session ids and chunk sources are kept in separate files that the policy and online reward code cannot read. Tables are keyed by chat, chunk and step; embeddings are stored once per distinct chunk text.

| Level | What is logged | Later use |
| --- | --- | --- |
| Run | Config and its hash, model ids, seeds, prompts, PCA mean and matrix, λ, β, sampling rate, fitted parameters, code version | Reproduction |
| Chunk, once per distinct text | The 1,024-value embedding, its norm, the 32 features, token counts, text reference, source (evidence session, simulated filler, ShareGPT, UltraChat), session and position, date, recency, frequency, duplicate-text group | Forgetting analysis; fitting other models without re-embedding |
| Decision, each time a chunk is drawn | Step, age, μ and σ per arm, predicted saving, score per arm, action, context size in chunks and tokens, number of chats the model had seen | Retention by need; estimated against observed need; main against greedy |
| Context, each step | Which chunks are kept, edited or deleted, and tokens in context | Retention curves; running cost |
| Label or reward | Chat, chunk, arm, source (training measured, training assumed 0, online agreed 0, online counterfactual), reader answer, judge verdict and what it was judged against, answer change, TD error | All results |
| Chat | Question type, unedited and final answers, agreement verdict, gold verdict, whether counterfactuals triggered, unprobed chunks, final tokens, the final edited context | Accuracy and token results; running a related compression method later on the same chats at matched tokens |
| Model | The posterior mean and 64×64 covariance after each chat | Recomputing any decision; learning curves |
| Call | Every reader, judge and editor call with its purpose, tokens, latency and cost | Controller and evaluation call counts |

Raw embeddings for every distinct chunk come to under 500 MB.

## Implementation

Build in the order below and stop at each check with a short report. Do not change the reward, splits or checks without asking.

### Modules

| Module | Responsibility |
| --- | --- |
| `data/lme.py` | Load chats, build chunks, make splits, apply the shared-session rule |
| `data/gold.py` | Gold answers, evidence flags, session ids, question types. Imported only by training labels, evaluation and analysis |
| `data/render.py` | Reader prompts, deletion and edit rendering |
| `clients/` | Reader, judge and editor clients with retries, a disk cache and the call log |
| `reward/train.py` | Counterfactual chats, gold-judged answer changes, λS offset |
| `reward/online.py` | Agreement judging, triggered counterfactuals, online rows |
| `features/encoder.py` | Embedding, mean, PCA, normalization, token counts, similarity |
| `models/gp.py` | Linear model behind `RewardGP`: arm covariance, fitting, chat-by-chat updates |
| `policy/schedule.py` | Shared draws |
| `policy/ucb.py` | The action rule and the sampling pool |
| `log/` | Writers for every level of the logging table |
| `eval/` | Cross-validation, replay, bootstrap, baselines, online runs |
| `analysis/forgetting.py` | Measures, environment plots, controller comparisons |
| `cli.py` | One command per build step |

### Core interfaces

```python
class Arm(IntEnum):
    DELETE = 0
    EDIT = 1                      # noop is never a model arm

@dataclass
class Row:                        # one observation of the answer change for one (chunk, arm)
    chat_id: str
    session_id: str               # with any answer_ prefix stripped
    chunk_index: int
    split: str                    # train | online
    arm: Arm
    x: list[float]                # 32 dims, chunk only
    pre_norm: float
    answer_change: float          # 0 or -1
    source: str                   # train_measured | train_assumed_zero | online_agreed_zero | online_counterfactual
    judged_against: str           # gold | unedited_answer | none
    savings_ktok: float           # realized
    original_ref: str
    edited_ref: str | None
    versions: dict[str, str]      # reader, judge, editor, encoder, PCA, config

class RewardGP(Protocol):
    def fit(self, rows: list[Row]) -> None: ...
    def condition(self, rows: list[Row]) -> None: ...        # parameters fixed
    def predict(self, x: Array) -> tuple[Array, Array]: ...  # mean[2], sd[2] of the answer change

def drawn(chat_id: str, step: int, chunk_index: int) -> bool:
    ...                           # fixed by schedule_seed; the same for every policy
```

### Default config

```yaml
data:
  file: longmemeval_s_cleaned.json
  split: {train: 300, online_answerable: 170, online_abstention: 30}
  pilot_chats: 30          # drawn from the training chats
  seed: 17
models:
  reader: mistral-5-0-nano
  judge: mistral-5-0-nano
  editor: mistral-5-0-nano
  encoder: Qwen/Qwen3-Embedding-0.6B   # its tokenizer counts tokens
  temperature: 0
  reasoning_effort: low    # the lowest setting the API offers
  reader_max_output_tokens: 2000
  judge_visible_words: 10
features: {pooling: native_last_token, pca_dim: 32, max_tokens: 8192}
gp:
  kernel: linear
  dtype: float64
  restarts: 5
  max_iter: 100
policy:
  sample_rate: 0.05
  schedule_seed: 17
  one_change_per_chunk: true
  lambda_grid: [0.0003, 0.001, 0.002, 0.004, 0.008]
  lost_chats_per_100: 2
  lambda_per_ktok: null    # set at the replay check
  beta: null               # set at the replay check from {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}
online_reward:
  reference: unedited_answer
  max_counterfactuals: 10
  rank_by: estimated_need
  pause_if_trigger_rate_above: 0.30   # over the first 50 chats
forgetting: {similarity: cosine_1024, threshold_percentile: 99.9}
eval: {random_seeds: 3, replay_random_orderings: 20, bootstrap: 2000}
```

Settings this design leaves to the code are under `impl:` in `ctxbandit/default.yaml`: API retries and concurrency, parameter bounds, the pilot thresholds, `pilot.filler_edit_sample: 25` and `pilot.agreement_noise_row: true`.

### Required tests

Data and labels:

- Features depend only on the chunk's text, never on history, age, question or evidence flags.
- Sessions are in timestamp order, and an unchanged chat renders to the benchmark's prompt.
- No question appears in both splits, and no training row comes from a session in an online chat, with `answer_` stripped.
- Row counts match the training-row table exactly, and chats that are not usable give none.
- Original and counterfactual prompts are both full chats and differ only at the one chunk.
- With a mock reader that needs both of two evidence chunks, deleting either gives an answer change of −1.
- Filler chunks trigger no reader call in training.
- A failed edit leaves the chunk unchanged and adds no row.
- Deleting every chunk of a session removes its header.
- The original chat is never modified.

Online reward and sampling:

- The policy and `reward/online.py` run with `data/gold.py` absent.
- Draws are identical across policies, baselines and replay for the same chat.
- A chunk that was changed, or whose edit failed, is never drawn again in that chat.
- With the model fixed, a chunk that gets noop gets noop at every later draw in that chat.
- When the answers agree, every changed chunk gets one row of 0 and no reader call is made.
- When they differ, at most 10 counterfactual calls are made, on the changed chunks with the highest estimated need.
- With a mock reader whose unedited answer is correct, the online counterfactual and the training label give the same answer change for the same chunk and action.

Model, policy and logs:

- The linear posterior matches a dense GP solve on a small dataset.
- Updating chat by chat matches one solve on all rows.
- On synthetic data with rare −1 labels and many duplicated zero rows, the fit recovers the noise within 20% and beats a constant mean.
- The model recovers a known synthetic function and arm correlation.
- Noop always has value 0. The policy picks it when both upper bounds are at or below 0, and picks edit on a tie.
- Every draw has a decision record, and recomputing it from the logged posterior and features reproduces the action.

### Build order

- [x] Load, chunk, split and flag the chats, with the data report
- [x] Clients, cache, rendering, mock reader and log writers
- [ ] Embeddings for every chunk, with the embedding report (running)
- [x] Training-label code with all tests passing
- [ ] Pilot check, reader check and cost projection, then approval for the full label run
- [ ] Training labels, filler check, label report and the environment plots on training chats
- [ ] Model fit and synthetic tests, then the model check
- [ ] Replay check, then freeze λ, β and the config
- [ ] Online runs and baselines, always noop first
- [ ] Forgetting analysis and results tables

| Report | Contents | Stop and ask if |
| --- | --- | --- |
| Data report | Chunks and evidence chunks per chat; chunk length by evidence flag and by source; one-sided chunks; the longest reader prompt; mean chat length and the λ bound it implies; the share of chunks drawn at least once; rows removed by the shared-session rule and the evidence chunks among them; the evidence share before and after it; the share of exact text copies; the source of each filler session | The shared-session rule changes the evidence share by more than 1.5 times in either direction |
| Embedding report | Chunks cut at 8,192 tokens; norms before normalization; variance kept by the 32 dimensions; τ and the distribution of frequency | — |
| Label report | Usable chats; answer change by question type and position; evidence chunks with answer change 0; the filler check | More than 5% of usable chats flip in the filler check |

The command line enforces the order. `labels` needs a passed pilot and `--approved`, `model-check` needs a label report with no stop-and-ask, `replay` needs a passed model check, and `online` needs the frozen config. `--override` starts a step after a stop was reported and decided.

### Data report results

Measured on the released file on Dec 29, 2026. No stop-and-ask was triggered. Token counts use the encoder's tokenizer.

| Item | Measured |
| --- | --- |
| Chats | 500: 470 answerable and 30 abstention |
| Chunks | 124,334; 199 to 311 per chat, mean 249 |
| Distinct chunk texts | 96,059; 22.7% of chunks are an exact copy of another chunk |
| Evidence chunks | 883; 1 to 6 per answerable chat, mean 1.88 |
| Chunk length | Evidence mean 531 tokens, filler mean 422 |
| Chunks by source, with mean tokens | Simulated filler 64,331 (526); UltraChat 30,125 (241); ShareGPT 24,395 (351); evidence sessions 5,483 (523) |
| Sessions by source | Simulated filler 8,557; UltraChat 5,173; ShareGPT 4,525; evidence 940 |
| One-sided chunks | 1,958, of which 3 are evidence |
| Longest reader prompt | 111,222 tokens |
| Mean chat length | 105,018 tokens, so the λ bound is 0.0095 |
| Chunks drawn at least once | 92.5% |
| Shared-session rule | Removes 13,070 of 74,633 training chunks and 62 of 566 training evidence chunks; the evidence share moves by a factor of 1.08 |
| Sessions listed out of timestamp order | In 211 chats; sorted on load |
| Sessions dated after the question | 1,475, in 76 chats; 75 are evidence sessions |
| Chats holding the same session twice | 13 |

Three smaller facts. Every flagged turn sits in a session whose id starts `answer_`, and no answerable chat lacks a flagged turn, so the fallback in chunk rule 5 is never used. 32 gold answers are integers and are read as text. 12 turns have empty content.

## Defaults to confirm

These were written in as defaults and can change without touching the rest of the design.

| Default | Value | Latest point to change it |
| --- | --- | --- |
| Sampling | Chunks are evaluated only when drawn, at 5% per step | Before the replay check |
| Tolerance for λ | At most 2 lost chats per 100 | Before the replay check |
| Reader check | 18 of 30 pilot chats usable | Before the pilot |
| Judge hand check | 45 of 50 match | Before the pilot |
| Reader output cap | 2,000 tokens | At the pilot |
| Extra runs | Longest-first, greedy with updates, frozen, filler check on all training chats | Each can be dropped before it runs |
| Counterfactual pause | More than 30% of the first 50 chats trigger | Before the online run |
| Similarity threshold τ | 99.9th percentile | Before the online run |
| Pilot filler-edit sample | 25 filler chunks per pilot chat | Before the pilot |
| Reasoning effort | `low`, to be replaced by the lowest value the API accepts for this model | Before the pilot |
| Agreement row in the pilot | On; report only, about 90 short judge calls | Before the pilot |

## Paper text to bring in line

The design now differs from the draft in these places.

- **Title.** "GP-UCB Bandit Controller" becomes "Bandit Controller"; the method section names the linear kernel and the UCB rule.
- **Section 3.1 and the introduction.** The controller no longer decides on each new turn as it arrives. It decides on a random sample of the chunks in context at each step. This is part of the method, not a later extension, and it is uniform sampling, not Lexicase selection.
- **Section 3.2.** The kernel is linear. Matérn 5/2 is a later extension.
- **Section 3.3.** Online rewards are scored against the original chat with one chunk changed, not against the edited context. "Privileged context in training phase only" holds as written.
- **Introduction, editing.** The editor is the reader model through its API, so "local models for text embedding and language editing" applies to the embedding only.
- **Introduction, forgetting.** "How recently and how often a turn is needed" overstates what this run tests. It tests whether retention follows need across chunks.
- **Introduction, cost.** "Fewer black-box calls and less training than existing methods" has no comparison behind it yet.
- **Length.** The call allows four pages including references, and the draft runs five.

## Limits

- **Myopic reward.** Each chunk is scored alone. Two chunks that are each safe to delete may not be safe together; end-of-chat accuracy is the check.
- **Redundant evidence.** A fact stated twice gets an answer change of 0 for each copy, so the policy can delete both. The pilot's redundancy row measures how often this happens.
- **One-step sums.** Replay adds one-step labels, so it is not accuracy.
- **Usable chats only.** Training rows come from chats the reader answers correctly, so the model overstates harm elsewhere.
- **Two meanings of answer change.** Training labels mean "still correct". Online rows mean "same as the unedited answer". They agree only where the reader was right. Where it was wrong or unstable, an online row can record a flip that has nothing to do with need, and nothing in this run measures how often.
- **Under-recorded harm online.** A chat whose answer survives gives every changed chunk 0, and a chat whose answer changes has at most 10 chunks probed. Unprobed chunks and unexplained chats are logged.
- **Rare signal.** Most labels are 0 and a few are −1, which a Gaussian model with one noise variance fits imperfectly.
- **Small margins.** The action threshold is near 0.001 of an answer, so results depend heavily on β, λ and calibration.
- **Evidence share.** The shared-session rule can shift how common evidence is among the training rows.
- **Duplicate text.** The same text can be evidence in one chat and filler in others, which lowers the estimated need for it.
- **One λ, one order, one seed.** The online run gives one point on the token–accuracy trade-off, from one chat order and one set of draws. A gap between main and greedy could be order luck.
- **One model in three roles.** Mistral 5 Nano reads, judges and edits. The judge hand check covers only gold judging; the agreement row is a report with no threshold.
- **Delayed savings.** Chunks wait to be drawn, so a recent chunk may still be in context when the chat ends.
- **Audit cost.** Online rewards need the unedited answer, which costs a second full-chat call in deployment.
- **Benchmark questions.** The policy learns what LongMemEval asks about, which may differ from real use.
- **Savings by source.** ShareGPT and UltraChat chunks are 44% of chunks and 30% of tokens, and they are never evidence. A model that only recognises them can pass the replay check, so the ranking against simulated filler is the evidence that it learned need.
- **Agreement judge.** Every online reward depends on it. The pilot's agreement row measures how often it says no when nothing changed, on 90 pairs of answers; it does not measure whether it misses real changes.
- **Dates after the question.** Some sessions, including 75 evidence sessions, are dated after the question date. They are kept, as the benchmark keeps them.
- **Repeated sessions.** 13 chats hold the same session twice, so deleting one copy of an evidence chunk can leave the answer unchanged.

## After the MVP

- [ ] Matérn 5/2 kernel
- [ ] Compare with at least one existing compression method, on the logged chats at matched tokens
- [ ] Test a second reader family without retraining
- [ ] An age or history input, with an environment where need decays, to test a learned recency effect
- [ ] Several questions per chat, to test frequency of need
- [ ] Online runs at other λ values, chat orders and seeds
- [ ] Always-edit run and a per-chunk gold diagnostic
- [ ] Report encoder size and cost per decision

## Sources

- [LongMemEval README](https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/README.md): cleaned release, fields, evidence flags, abstention ids and chat length
- LongMemEval `src/generation/run_generation.py` and `src/evaluation/evaluate_qa.py`: reader prompt layout, the sort of sessions by date and the judge's scoring rule
- LongMemEval `data/custom_history/sample_haystack_and_timestamp.py`: filler sources, session ids and the shuffling of evidence sessions
- Anderson and Schooler (1991), "Reflections of the Environment in Memory", Psychological Science 2(6): need probability, the retention rule and Figures 6 and 7
- [Mistral 5 Nano model page](https://docs.mistral.ai/models/mistral-5-nano.md): model ids, context window and pricing
- [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B): layers, pooling, embedding size and sequence length
