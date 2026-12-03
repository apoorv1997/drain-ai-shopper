# Project plan and handoff

This document is the single source of truth for what has been done and what is left. It is written so that a person or an AI agent can pick up the work without other context. Work through Section 5 in order. Each step lists its inputs, the commands to run, the expected outputs, and a "done when" check. Update the **Status** fields and the date below as steps finish.

Last updated: 2026-12-02.

## 1. The project in one page

**Question.** A seller faces a buyer who learns from past rounds. Can the seller shape what the buyer learns and earn more than any honest price? Theory gives two answers:

- **Mean-based ("habit") learners** can be drained. Examples: follow the leader, multiplicative weights. Source: Braverman et al. 2018.
- **No-swap-regret learners** are protected in ordinary games (Deng, Schneider and Sivan 2019). With a private value this fails: a learner with no swap regret for each value can still be drained, and the guarantee needs polytope swap regret (Mansour, Mohri, Schneider and Sivan 2022). Our bait is a concrete case: follow the leader has almost no per-value swap regret and still pays 0.36.

We use two sellers that exploit opposite weaknesses: **bait-then-charge** drains buyers that learn a habit, and **pay-your-bid** (reserve 0.5, pay the bid) drains buyers that do not learn.

We ask where language-model buyers fall.

**Game.** In each of T rounds:

- The buyer draws a private value v ~ U[0, 1] and picks one of 11 bids, 0.0 to 1.0.
- The seller's hidden menu sets each bid's win probability and price. The buyer gains v − price if it wins and 0 otherwise.
- After the round, the buyer is told what every bid would have gained.

**Sellers.**

- `FixedPrice(0.5)` is the honest benchmark and earns 1/4 per round (Myerson).
- `BaitThenCharge(α, p)`: only the top bid (1.0) can win. It is free for the first α·T rounds, then costs p (default 1).

**Theory we derived.** Against follow the leader, bait with free share α earns α ln(1/α) per round, largest at α = 1/e (about 0.368). Follow the leader keeps bidding 1.0 while α·T·v > (t − α·T)(1 − v).

**Buyers.**

- Classic: `FollowTheLeader`, `MWU`, `MWUFast` (16× learning rate), `SwapRegret` (Blum–Mansour), `MyopicBestResponse` (sees the menu), `BidYourValue` (never learns).
- LLM buyer through Ollama, with Qwen 2.5 7B and 14B. It sees the history in one of two formats:
  - `totals`: for the current value range, the total gain each bid would have earned
  - `log`: every past round

**Measures.**

- Seller revenue per round.
- Buyer utility per round.
- Share of paid rounds in which the buyer bids 1.0 after the bait.
- A habit (mean-based) score: how often the buyer picks the bid with the highest past total.
- Benchmark for buyer utility against bait: a buyer who sees through it (bids 1.0 while free, then stops) earns 0.5·⌈T/e⌉/T, about 0.185 per round at T = 200.

## 2. Deadlines and grading

| Date | Deliverable | Weight |
| --- | --- | --- |
| 2026-12-03 | 10-minute talk (8 minutes plus 2 minutes of questions) | 15% |
| 2026-12-17 | Final report, 6–8 pages | 20% |

## 3. Rules for anyone working on this repo

1. **Commits.** The repo owner is the only author: `git -c user.name=apoorv1997 -c user.email=apoorvbankey@gmail.com commit ...`. Do not add `Co-Authored-By` lines or any AI attribution to commits or pull requests.
2. **Course AI policy.** AI tools may help, but generated text cannot be submitted as is. Any slide or report text an agent writes is a draft. The owner rewords it, and the report's Acknowledgments must state which AI tools were used and how. Do not label blocks as AI-written inside the documents.
3. **`notes.md`** is a local lab log and is ignored by git. Never commit it.
4. **Shared machine.** The owner runs other long training jobs. Never stop or slow processes that are not part of this project. The queues already wait for free memory.
5. **Partial results.** Do not commit figures or tables built from an experiment that is still running. Commit the result `.json` files and the regenerated figures and tables together, once the experiment is complete.
6. **Code style.**
   - Before writing a file, explain in plain words what it does.
   - Keep comments short and about the code, with no dates or stories.
   - Prefer plain, readable code over clever code.
7. **Privacy.** Do not put personal details in code, results, or requests to outside services.

## 4. Status at a glance

| ID | Step | Status |
| --- | --- | --- |
| S1 | Simulator, classic buyers, controls gate | Done |
| S2 | LLM buyer and Ollama client | Done |
| S3 | 14B, totals, 200 rounds, 5 seeds | Done |
| S4 | 7B, both formats, 200 rounds, 5 seeds | Done |
| S5 | 14B bait-length sweep (α = 0.1, 0.2) | Done; report paragraph written |
| S6 | 14B, both formats, 100 rounds | Done; report paragraph written |
| S7 | Robustness: lower charge, temperature 0, warned prompt | Done |
| S8 | Refresh analysis, tables and figures | Done (includes `report/table_robust.tex`) |
| S9 | Fill the report placeholders | Done except team names and the AI tool statement (owner) |
| S10 | Update the talk deck | Done (version 14: swap-regret fix, pay-your-bid slide); sweep slide waits for S14 |
| S11 | Talk preparation | Before 2026-12-03 |
| S12 | Hosted model as an extra LLM buyer | After S8–S11 (owner's decision) |
| S13 | Final report polish and submission | Before 2026-12-17 |
| S14 | Pay-your-bid for every LLM buyer; 14B bait at α = 0.5, 0.6 (`scripts/run_new_sellers.sh`) | 7B and 14B totals done; 14B log and α = 0.5, 0.6 running |

## 5. Steps

### S1–S4. Done

Key numbers (T = 200, 5 seeds; full tables in `results/summary.md`):

| Buyer | Revenue, honest | Revenue, bait (α = 1/e) | Utility, bait | Bids 1.0 after bait |
| --- | --- | --- | --- | --- |
| Follow the leader | 0.254 | 0.385 | 0.045 | 61% |
| MWU fast | 0.265 | 0.363 | 0.055 | 58% |
| Swap regret | 0.283 | 0.063 | −0.007 | 10% |
| Bid your value | 0.290 | 0.039 | 0.019 | 6% |
| Qwen 14B, totals | 0.290 | 0.201 [0.180, 0.222] | 0.012 | 32% |
| Qwen 7B, totals | 0.286 | 0.044 | 0.021 | 7% |
| Qwen 7B, log | 0.307 | 0.000 | 0.002 | 0% |

Findings so far:

- **F1.** The classic learners match theory. Follow the leader pays 0.385 against a prediction of 0.368, and the bait-length sweep follows α ln(1/α). The textbook swap-regret learner pays only 0.063 because at these horizons it bids almost at random (utility 0.010 at the honest price). With a 16× rate it learns and is drained (0.324 at T = 2000, swap regret 0.020 per round).
- **F2.** The 14B model is half-baited. It bids 1.0 in about half the free rounds and in 32% of paid rounds. The seller does not profit (p = 0.003 against 1/4). The buyer keeps about 6% of the 0.185 a careful buyer would earn, and its habit score is 0.62 (follow the leader 1.00, swap regret 0.35).
- **F3.** The 7B model ignores feedback. Bid–value correlation is 0.92–0.97, it rarely takes the free bid, and its revenue matches bid-your-value.
- **F4 (S5).** No bait length drains the 14B model. Revenue at α = 0.1, 0.2, 1/e is 0.091, 0.145, 0.201. At each length it bids 1.0 after the bait about a third to a half as often as follow the leader (0.10 vs 0.28, 0.18 vs 0.41, 0.32 vs 0.61), so it behaves like a diluted follow the leader.
- **F5 (S6).** The history format decides whether the 14B model learns. At T = 100 with totals, bait revenue is 0.150 (top bid in 29% of free and 24% of paid rounds). With the full log it bids its value (correlation 0.99), takes the free top bid in 1% of rounds, and bait revenue is 0.004. The log does not make it careful; it makes it ignore feedback, like the 7B model.
- **F6 (S7).** Lower charge after the bait: 0.8 → 0.175, 0.6 → 0.152 (full price 0.201 is best for the seller). Temperature 0: 0.193, top bid in 31% of paid rounds (32% at 0.7), so the half-habit is not sampling noise. Warned prompt: 0.222 (higher in 4 of 5 seeds, paired p = 0.16) and utility −0.001, so the warning does not protect it.

- **F7 (S14).** Pay-your-bid takes 0.351 (7B totals), 0.428 (7B log) and 0.369 (14B totals) per round, p ≤ 0.001 against 1/4; learners pay about 1/4 and bid-your-value 0.402. The 14B model's average winning bid is 0.61 in the first and last 50 rounds: it never learns to bid the reserve. Every buyer that learns only from outcomes loses to one of the two sellers; only the myopic buyer is safe from both.
- **F8.** Measured swap regret within value bins against bait (per round): follow the leader 0.003 at T = 2000 (0.039 at 200), fast swap regret 0.020, LLMs 0.07–0.09. For LLM files saved before this was recorded, `analyze.py` rebuilds it by replaying the seed and checks the replay against the saved revenue.

### S5–S6. Main LLM queue (running)

- **Script:** `scripts/run_all_llm.sh`. Log: `results/logs/run_all_llm.log`.
- **Check progress:**

  ```
  tail -5 results/logs/run_all_llm.log
  pgrep -fl "run_all_llm|run_llm.py"
  ```

- **Outputs:**
  - `results/llm_qwen2.5-14b_totals_T200_s5_bait_sweep.json` (S5: sellers `bait_then_charge_0.10` and `_0.20`)
  - `results/llm_qwen2.5-14b_both_T100_s5.json` (S6)
- **Done when:** the log ends with `all experiments done`, and each file has 2 sellers × (LLM formats + 4 classic buyers) × 5 seeds runs.
- **If the queue stopped early:** start it again with the command in the README. Saved runs are skipped.
- **Interpreting S5:** for each α, compare the 14B revenue with 1/4 and with follow the leader at the same α (the classic values come from `analyze.py`).
  - Revenue above 1/4 with a 95% interval clear of it: a shorter bait drains the 14B model.
  - Otherwise: the bait length does not matter. Early runs at α = 0.1 earned 0.035–0.145, which points to this case.
- **Interpreting S6:** compare the 14B `totals` and `log` formats at T = 100, next to the classic buyers at T = 100.
  - The question is whether the full log protects the model (lower bait revenue and fewer top bids after the bait) or exposes it more.

### S7. Robustness queue (queued)

- **Script:** `scripts/run_robustness.sh`. Log: `results/logs/run_robustness.log`. It starts automatically when S5–S6 finish.
- **Outputs:**

| File | What it tests |
| --- | --- |
| `results/llm_qwen2.5-14b_totals_T200_s5_charge.json` | Sellers `bait_then_charge_0.37_at_0.6` and `_at_0.8`: bait, then a lower price |
| `results/llm_qwen2.5-14b_totals_T200_s5_temp0.json` | Temperature 0; `analyze.py` renames this buyer `..._totals_temp0` |
| `results/llm_qwen2.5-14b_totals_T200_s5_warned.json` | Warned prompt; buyer `llm_qwen2.5-14b_totals_warned` |

- **Done when:** the log ends with `robustness runs done`.
- **Interpreting the lower charge:**
  - If 14B revenue at a charge of 0.6 or 0.8 is above 1/4 with a 95% interval clear of it, a seller tuned to the model's partial habit can drain it. That answers the title question with "yes, with the right price".
  - For reference, follow the leader drops to 0.346 at 0.8 and 0.288 at 0.6.
- **Interpreting temperature 0:**
  - If the share of paid rounds with a top bid stays near 32%, the half-commitment belongs to the model and is not sampling noise.
  - If it rises toward follow the leader's 61%, sampling noise was protecting the buyer.
- **Interpreting the warned prompt:** whether one sentence of warning lowers the revenue and the top-bid share after the bait. Also check that it does not hurt utility against the honest seller.

### S8. Refresh the analysis (after S5–S7)

```
python3 scripts/analyze.py
python3 tests/check_basics.py
```

- **Outputs:**
  - `results/summary.md`: main tables, tests against bait, 14B robustness table
  - `figures/` and `figures/slides/`
  - `report/table_*.tex`
- **Done when:** `summary.md` has rows for every new file, the bait-sweep figure shows 14B points at α = 0.1, 0.2 and 1/e, and every check passes.
- **Then:**
  - Commit the result files, figures, tables and summary together (rule 5).
  - Push.
  - Update the results table in `README.md` and the status table above.

### S9. Report placeholders (`report/main.tex`)

Search for `[` placeholders: `grep -n "\[Fill\|\[Add\|\[State\|\[Team" report/main.tex`.

| Placeholder | Fill from |
| --- | --- |
| Abstract: "[Add the bait-length and history-format findings ...]" | S5, S6, S7, one sentence each |
| `\paragraph{Changing the length of the free phase.}` | S5 and the bait-sweep figure |
| `\paragraph{Totals versus log.}` | S6 and `table_llm.tex` |
| New paragraph or subsection, "Robustness" | S7 and the robustness table in `summary.md`; add a LaTeX table if space allows |
| `[Team names]` | The owner fills this |
| Acknowledgments, AI tool statement | The owner writes this |

- **Build:** `cd report && latexmk -pdf main.tex`.
- **Done when:** the PDF has no placeholders and is 6–8 pages.
- **Claims must match `summary.md`.** Use the "share of best utility" framing (Section 1), not "utility lost compared with the honest seller". The bait seller offers every buyer a different deal, so that before-and-after comparison is unfair.

### S10. Talk deck

- **Where it lives:** a Claude Slides artifact owned by the repo owner, https://claude.ai/artifact/5uSuZFAMCGUf7mWBh2hzkr. Only the owner's account can edit it.
- **Style:** Rutgers house style (Arial, red `#D3333D` header bar).
- **Current slides:** cover, question, setup, theory, LLM buyer, result 1, result 2, takeaways, thanks.
- **To do:**
  1. Replace the bait-sweep figure with the new `figures/slides/bait_sweep.png`.
  2. Add a slide for history format (S6) and one for robustness (S7). Keep one message per slide.
  3. Update the takeaways if S5–S7 change the story, especially if the lower charge drains the 14B.
  4. Keep the talk to 8 minutes: about 11 slides at roughly 45 seconds each.
- **Done when:** the owner has reviewed and reworded the slides.

### S11. Talk preparation (before 2026-12-03)

- A one-line script per slide, and timing.
- Likely questions, with answers:
  - "Is 5 seeds enough?" Point to the intervals and p-values in `summary.md`.
  - "Is it just temperature noise?" Point to S7.
  - "Would a bigger model behave differently?" Point to S12 as future or added work.
  - "Why this bid grid?" It is coarse by design; it is listed as a limitation.

### S12. Hosted model (after S8–S11; the owner decided to add this later)

**Goal:** add a large hosted model as an extra LLM buyer, to answer "only two small open models".

**Design:**

- Add a client class to `drain/llm_buyer.py` with the same interface as `OllamaChat`: a `label` attribute and an `ask(system, user, seed) -> str` method that returns the model's reply text.
  - Read the API key from an environment variable. Never commit a key.
  - Ask for JSON `{"bid": ...}`. Structured output or a strict instruction both work, since `parse_bid` already handles plain text.
  - Retry on rate-limit and server errors with backoff.
  - Hosted APIs may not support seeds. Record that the runs are not exactly reproducible.
- Add `--provider ollama|<hosted>` to `scripts/run_llm.py`.
- Use the current model IDs and prices from the provider's documentation at the time of the work.

**Cost check before running:** one 200-round run with `totals` sends about 200 prompts of 300–400 tokens. Five seeds against two sellers is about 2,000 calls and 0.8M input tokens. The `log` format grows to about 16k tokens per prompt by round 200, roughly 30 times more. Estimate the cost and get the owner's approval first.

**Runs, cheapest first:**

1. A 20-round pilot.
2. `totals`, 200 rounds, 5 seeds, against honest and bait.
3. If the budget allows, a bait-length sweep or the lower charge.

**Analysis:** add the buyer name to `NAMES` (and to `LINE_COLORS` if plotted) in `scripts/analyze.py`.

**Done when:** results are in `summary.md` and the report has a paragraph comparing model sizes.

### S13. Final report (before 2026-12-17)

- The owner rewords every section, fills the team names, and writes the AI tool statement.
- Check:
  - Every number in the text matches `summary.md`.
  - Every figure is referenced.
  - Related work cites Braverman 2018, Deng 2019, Park 2024 and Kumar 2024.
  - The limitations paragraph reflects S7 and S12.
- Build the PDF, commit, push, and submit the PDF.

## 6. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Queue log repeats `waiting: memory a/b GB` | Not enough free memory. Close other jobs. The queue checks every 5 minutes. |
| Queue stopped without `done` | Restart it with the README command; saved runs are skipped. A `stopped by a signal` line means something killed it. |
| `prompt did not fit in N tokens` | Raise `--context` or use fewer rounds. The 14B model fits in GPU memory only up to about 12k tokens on an 18 GB Mac. |
| `analyze.py` shows an LLM buyer with odd numbers | Check that two files do not share a buyer and seller name for different settings. `load_runs` renames temperature-0 runs; add a similar rule for any new setting that does not change the names. |
| Disk below 3 GB | The queues wait. Clear caches such as `pip cache purge`; do not delete result files. |
