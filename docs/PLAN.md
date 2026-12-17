# Project plan and handoff

This is the single source of truth for what has been done, what is running, and what is left. It is written so that a teammate, or an AI agent, can take over without other context.

- Section 4 lists every step and its status.
- Section 6 covers the one step still running (S14).
- Section 7 is a recipe for adding any new test or run.

Update the status table and the date below whenever a step changes.

Last updated: 2026-12-17.

## 1. The project in one page

**Question.** A seller faces a buyer who learns from past rounds. Can the seller shape what the buyer learns and earn more than any honest price? We ask where language-model (LLM) buyers fall.

**What theory says.**

- **Mean-based ("habit") learners**, such as follow the leader and multiplicative weights, can be drained (Braverman et al. 2018).
- **No-swap-regret learners** are protected in ordinary games (Deng, Schneider and Sivan 2019). A buyer with a private value plays a Bayesian game, where this fails. A learner with no swap regret for each value can still be drained; the guarantee needs *polytope* swap regret (Mansour, Mohri, Schneider and Sivan 2022). Our bait is a concrete case: follow the leader has almost no swap regret within each value bin and still pays 0.36.

**Game.** In each of T rounds:

- The buyer draws a private value v ~ U[0, 1] and picks one of 11 bids, 0.0 to 1.0.
- The seller's hidden menu sets each bid's win probability and price. The buyer gains v − price if it wins and 0 otherwise.
- After the round, the buyer is told what every bid would have gained (full feedback).
- Learners keep separate statistics for 10 value bins.

**Sellers** (`drain/sellers.py`). Each one targets a different weakness.

| Seller | Rule | Learner pays | Non-learner pays |
| --- | --- | --- | --- |
| `FixedPrice(0.5)`, "honest" | Bids ≥ 0.5 buy at 0.5 | 1/4 (Myerson, the best honest revenue) | about 1/4 |
| `BaitThenCharge(α, p)`, "bait" | Only bid 1.0 wins: free for the first α·T rounds, then costs p (default 1) | α ln(1/α) from follow the leader; 0.368 at α = 1/e | almost nothing |
| `PayYourBid(0.5)`, "pay-your-bid" | Bids ≥ 0.5 win and pay the bid | 1/4 (it learns to bid exactly 0.5) | 0.40 when it bids its value |

**Buyers** (`drain/buyers.py`, `drain/llm_buyer.py`).

- **Classic buyers:**
  - follow the leader
  - MWU at the textbook learning rate and at 16× (`mwu_fast`)
  - Blum–Mansour swap regret at the textbook rate and at 16× (`swap_regret_fast`)
  - a myopic buyer that sees the menu
  - bid-your-value, which never learns
- **LLM buyer:** Qwen 2.5 at 7B and 14B through Ollama. It sees the history in one of two formats:
  - `totals`: for the current value bin, the total gain each bid would have earned
  - `log`: every past round

**Measures**, all recorded per run:

- seller revenue per round
- buyer utility per round
- share of paid rounds with bid 1.0 after the bait
- habit score: how often the buyer picks the bid with the highest past total
- swap regret per round within value bins

A buyer who sees through the bait (bids 1.0 while it is free, then stops) earns 0.5·⌈T/e⌉/T, about 0.185 per round at T = 200. We report utility against bait as a share of that.

## 2. Deadlines and grading

| Date | Deliverable | Weight |
| --- | --- | --- |
| 2026-12-03 | 10-minute talk (8 minutes plus 2 minutes of questions) | 15% |
| 2026-12-17 | Final report, 6–8 pages | 20% |

## 3. Rules for anyone working on this repo

1. **Access.** The GitHub repo (`apoorv1997/drain-ai-shopper`) is private. The owner adds teammates as collaborators. The talk deck is a Claude artifact on the owner's account; teammates see it only if the owner shares it.
2. **Commits.** Teammates commit under their own names. An AI agent working for the owner commits as the owner: `git -c user.name=apoorv1997 -c user.email=apoorvbankey@gmail.com commit ...`. Never add `Co-Authored-By` lines or AI attribution to commits or pull requests.
3. **Course AI policy.** AI tools may help, but generated text cannot be submitted as is. Slide and report text written by an agent is a draft; a team member rewords it. The report's Acknowledgments must state which AI tools were used and how. Do not label blocks as AI-written inside the documents.
4. **`notes.md`** is a personal lab log, ignored by git. Never commit it.
5. **Shared machine.** On the owner's Mac, never stop or slow processes that are not part of this project. The queues wait for free memory on their own.
6. **Partial results.** Commit figures, tables and `summary.md` only from complete experiments. A partly finished result `.json` may be committed so that someone else can resume it; `analyze.py` leaves 14B sweep points out until all 5 seeds have run.
7. **Code style.**
   - Before writing a file, explain in plain words what it does.
   - Keep comments short and about the code, with no dates or stories.
   - Prefer plain, readable code.
8. **Privacy.** Keep personal details out of code, results and requests to outside services. Never commit an API key.

## 4. Status at a glance

| ID | Step | Status |
| --- | --- | --- |
| S1 | Simulator, classic buyers, controls gate (`run_controls.py`) | Done. The gate now checks habit learners drained and myopic protected; swap regret is reported, not gated. |
| S2 | LLM buyer and Ollama client | Done |
| S3 | 14B, totals, 200 rounds, 5 seeds | Done |
| S4 | 7B, both formats, 200 rounds, 5 seeds | Done |
| S5 | 14B bait-length sweep, α = 0.1 and 0.2 | Done |
| S6 | 14B, both formats, 100 rounds | Done |
| S7 | Robustness: lower charge, temperature 0, warned prompt | Done |
| S8 | Analysis, tables, figures (`analyze.py`) | Done; rerun after S14 |
| S9 | Report text | Done except `[Team names]` and the AI tool statement (team) |
| S10 | Talk deck | Done, version 17 (12 slides), including the 14B log point. The sweep slide waits for α = 0.5, 0.6. |
| S11 | Talk preparation | Team, before 2026-12-03 |
| S12 | Hosted model as an extra LLM buyer | Done: Claude Haiku 5.5 (5 seeds) and Sonnet 5.5 (3 seeds), running totals, thinking off. Results and note in `results/claude/` |
| S13 | Final report polish and submission | Team, before 2026-12-17 |
| S14 | Pay-your-bid for every LLM buyer; 14B bait at α = 0.5, 0.6 | Pay-your-bid done for all four LLM buyers. α = 0.5, 0.6: 2 of 10 runs done, queue stopped; see Section 6 |
| S15 | LLM buyer shown each round's menu (`--rules`) | Done for Qwen 7B (`results/rules_shown/`, note in `results/rules_shown_note.md`), Claude Haiku 5.5 (`results/claude/`) and GPT-4.1 mini (`results/more_llms/`). Not in `analyze.py`; summarise with `scripts/analyze_llm_extra.py` |
| S16 | More LLM buyers through OpenRouter; H4 protections | Done: Qwen 2.5 72B and GPT-4.1 mini (totals, 5 seeds, 3 sellers); GPT-4.1 mini with rules shown, with recent gains (`--recent 3`, `--recent 10`), and totals vs full log at T = 100. Results and note in `results/more_llms/` |

## 5. Results so far

T = 200 and 5 seeds unless noted. The full tables, with standard errors, 95% intervals and tests, are in `results/summary.md`.

| Buyer | Honest | Bait (α = 1/e) | Pay-your-bid | Swap regret vs bait | Bids 1.0 after bait |
| --- | --- | --- | --- | --- | --- |
| Follow the leader | 0.254 | **0.385** | 0.249* | 0.003* | 61% |
| MWU fast | 0.265 | **0.363** | 0.247* | 0.004* | 58% |
| Swap regret fast | 0.284 | 0.254 (0.324*) | 0.242* | 0.020* | 40% |
| Swap regret, textbook | 0.283 | 0.063 | **0.349*** | 0.083* | 10% |
| Myopic (sees the rules) | 0.266 | 0.000 | 0.250* | 0 | 0% |
| Bid your value | 0.290 | 0.039 | **0.402*** | 0.056* | 6% |
| Qwen 14B, totals | 0.290 | 0.201 [0.180, 0.222] | **0.369** [0.330, 0.409] | 0.078 | 32% |
| Qwen 7B, totals | 0.286 | 0.044 | **0.351** | 0.074 | 7% |
| Qwen 7B, log | 0.307 | 0.000 | **0.428** | 0.089 | 0% |
| Qwen 14B, log (T = 100) | 0.310 | 0.004 | **0.397** [0.368, 0.425] | 0.106 | 1% |

\* at T = 2000.

**Findings.**

- **F1. The simulator matches theory.** Follow the leader pays 0.385 against a predicted 0.368, and the bait-length sweep follows α ln(1/α).
- **F2. Low swap regret does not protect.**
  - The textbook swap-regret learner pays only 0.063 because at these horizons it bids almost at random: its utility at the honest price is 0.010, against about 0.13 for the others.
  - At 16× it learns, and it is drained: 0.324 at T = 2000, with swap regret 0.020 per round.
  - Follow the leader has swap regret 0.003 per round and pays 0.363.
- **F3. The 14B model is half-baited.**
  - It bids 1.0 in about half of the late free rounds and in 32% of paid rounds.
  - The bait seller does not profit (p = 0.003 against 1/4).
  - The buyer keeps about 6% of the 0.185 it could earn.
- **F4. No bait we tried drains the 14B model.**
  - Free share α = 0.1, 0.2 and 1/e earn 0.091, 0.145 and 0.201.
  - A lower charge after the bait (0.8, 0.6) earns 0.175 and 0.152.
  - At each α the model bids 1.0 after the bait about half as often as follow the leader. α = 0.5 and 0.6 are pending (S14).
- **F5. The history format decides whether the 14B model learns.**
  - At T = 100 with totals, bait earns 0.150.
  - With the full log it bids its value (correlation 0.99), and bait earns 0.004.
- **F6. Robustness of the half-habit.**
  - At temperature 0 it is unchanged: 0.193, with 31% of paid rounds at 1.0.
  - A warning in the prompt does not protect the model: 0.222, paired p = 0.16.
- **F7. Ignoring feedback is not safe.**
  - Pay-your-bid takes 0.35–0.43 per round from every LLM buyer (7B totals 0.351, 7B log 0.428, 14B totals 0.369, 14B log 0.397; all p ≤ 0.001 against 1/4), while learners pay 1/4.
  - The 14B model's average winning bid is 0.61 in both the first and the last 50 rounds: it never learns to bid the reserve.
- **F8. Overall.** Every buyer that learns only from outcomes loses to one of the two sellers. Only the myopic buyer, which reads the rules, is safe from both.
- **F9. Hosted models are drained, Qwen is not** (S12, S16; `results/claude/claude_note.md`, `results/more_llms/note.md`).
  - With totals, bait earns 0.357 from Claude Haiku 5.5, 0.347 from Claude Sonnet 5.5 and 0.399 from GPT-4.1 mini, against 0.385 from follow the leader.
  - Qwen 72B escapes like 7B and 14B (0.200): it takes the free item in only 26% of free rounds. Unlike them it is mostly safe against pay-your-bid (0.292).
- **F10. Protections (H4) depend on the model** (S15, S16).
  - With the full log at T = 100, GPT-4.1 mini escapes the bait: 0.068 against 0.358 with totals (paired −0.290, p < 0.001).
  - Recent gains next to the totals help a little: bait earns 0.377 with a 10-round window and 0.363 with a 3-round window, against 0.399.
  - Rules shown protect Claude Haiku (0.069) but not GPT-4.1 mini (0.375), which keeps bidding 1.0 in 60% of paid rounds while the menu shows the price is 1.

## 6. S14: the step still running

**Script:** `scripts/run_new_sellers.sh`. **Log:** `results/logs/run_new_sellers.log`.

| Part | Command inside the script | Output file | Status |
| --- | --- | --- | --- |
| 1 | 7B, both formats, 200 rounds, `--sellers paybid:0.5` | `results/llm_qwen2.5-7b_both_T200_s5_paybid.json` | Done |
| 2 | 14B, totals, 200 rounds, `paybid:0.5` | `results/llm_qwen2.5-14b_totals_T200_s5_paybid.json` | Done |
| 3 | 14B, log, 100 rounds, context 10240, `paybid:0.5` | `results/llm_qwen2.5-14b_log_T100_s5_paybid.json` | Done: 0.397 |
| 4 | 14B, totals, 200 rounds, `bait:0.5,bait:0.6`, `--tag bait_sweep` | appended to `results/llm_qwen2.5-14b_totals_T200_s5_bait_sweep.json` | **To do.** Seeds 0–1 at α = 0.5 are saved (0.19, 0.17); seeds 2–4 at 0.5 and all of 0.6 remain. The queue was stopped on 2026-12-02 at 22:45 because the Mac kept sleeping with thermal warnings (lid closed). |

**Check progress:**

```
tail -5 results/logs/run_new_sellers.log
pgrep -fl "run_new_sellers|run_llm.py"
```

**If it stopped** (no process, and the log does not end with `new seller runs done`), restart it from the repo root. Saved runs are skipped.

```
perl -MPOSIX -e 'setsid; exec @ARGV' caffeinate -i sh scripts/run_new_sellers.sh >> results/logs/run_new_sellers.log 2>&1 &
```

Restarting runs only part 4; parts 1–3 are skipped. It takes about an hour. Keep the Mac plugged in with the lid open, because `caffeinate -i` does not stop lid-close sleep. `analyze.py` leaves a 14B sweep point out until all 5 seeds have run, so a partial file never shows in a table or figure.

**Run it on a different machine** (needs Ollama 0.18+, about 12 GB free memory, and the models pulled): clone, install, then run part 4 by hand. The output file has the same name and the 2 saved seeds are skipped. Copy it back into `results/` and commit it.

```
python3 scripts/run_llm.py --seeds 5 --model qwen2.5:14b --history totals --rounds 200 --context 4096 --sellers bait:0.5,bait:0.6 --tag bait_sweep
```

Different hardware gives the same seeds and prompts, but the model's sampling can differ slightly between Ollama versions or GPUs. Note the machine in the commit message.

**Done when:** the log ends with `new seller runs done`. Each part adds 5 seeds per LLM buyer, plus the classic buyers on the same seeds.

**How to read the results:**

- **14B log against pay-your-bid** (done): 0.397, as expected for a buyer that bids its value.
- **14B bait at α = 0.5 and 0.6.**
  - Revenue = (1 − α) × (share of paid rounds at bid 1.0). Beating 1/4 needs that share above 0.50 at α = 0.5 and above 0.63 at α = 0.6.
  - If the 95% interval is clear of 1/4, the claim "no bait we tried drains it" becomes "a long enough bait drains it". Change the abstract, the sweep paragraph, the deck's sweep slide and takeaway 1.
  - Otherwise, the claim now covers α from 0.1 to 0.6.

**After S14 finishes**, in this order:

1. `python3 scripts/analyze.py` and `python3 tests/check_basics.py` (every line `ok`).
2. Check `results/summary.md`:
   - The "Tests against pay-your-bid" table has a Qwen 14B log row.
   - The bait sweep table has 14B values at 0.50 and 0.60.
3. Look at the figures:
   - `figures/bait_sweep.png` now has 14B points at 0.5 and 0.6. If a label overlaps, adjust the `nudge` values in `figure_bait_sweep`.
4. Update the report text (`report/main.tex`):
   - "Changing the length of the free phase" paragraph: add α = 0.5 and 0.6.
5. Build with `cd report && latexmk -pdf main.tex`. The PDF must stay at 8 pages or fewer; shrink a figure's `width=` if it grows.
6. Update this file's Section 5 table and F4/F7, and the README results table.
7. Commit the result files with the regenerated summary, figures and tables, then push.
8. Deck, owner only:
   - Upload `figures/slides/bait_sweep.png` and swap it into the "sweep" slide.
   - Update the first card: "Free for 10–37%" becomes "Free for 10–60%", with the new revenues.

## 7. Recipe: adding a new test or run

**A new seller.**

1. Add a class to `drain/sellers.py` with a `name` and `menu(round_index, num_rounds) -> Menu`. A `Menu` holds `win_prob` and `price`, one entry per bid.
2. Give it a short spec in `make_seller` in `scripts/run_llm.py`, as was done for `paybid:R`.
3. Teach `seller_from_name` in `scripts/analyze.py` its name. Swap regret for old LLM files is rebuilt from it.
4. Add it to `sellers` in `scripts/run_controls.py` and run `python3 scripts/run_controls.py`. This shows what the classic buyers pay in about 10 seconds; do it before spending hours on LLM runs.
5. Add a check with a hand-computed number to `tests/check_basics.py`, and add the check to the list at the bottom of that file.

**A new LLM run.**

```
python3 scripts/run_llm.py --model <ollama model> --history totals|log|both --rounds 200 --seeds 5 \
    --context 4096 --sellers <specs> [--temperature 0.7] [--warned] --tag <short tag>
```

- Output: `results/llm_<model>_<history>_T<rounds>_s<seeds>_<tag>.json`. It saves after every run and resumes when run again.
- Run a 20-round, 1-seed pilot first and check that the `bad` column is 0.
- Context window: the `totals` prompt is under 1k tokens; the `log` prompt grows by about 80 tokens per round. The run stops with an error if a prompt fills `--context`.
- Long runs: write a queue script like `scripts/run_new_sellers.sh` (memory and disk gates, `ollama stop` between models) and start it detached with the `perl ... setsid` command above.

**Getting it into the analysis** (`scripts/analyze.py`):

- **New buyer name:** add it to `NAMES`, plus `LINE_COLORS` if it is plotted. A setting that does not change the buyer or seller name (as temperature does not) would collide with existing runs. Give it a suffix in `load_runs`, the way `_temp0` files are handled.
- **New seller name:** add a constant next to `HONEST`, `BAIT` and `PAYBID`, and decide which table it belongs in:
  - `write_summary` and `stats_lines` for `summary.md`
  - `write_latex_tables` for the report
- **Report rows:** the two-seller table and figure use `TWO_SELLER_ROWS`; the main table uses `main_rows`.
- **Bait sweep:** new free shares go in `shares` in `bait_sweep`. The classic buyers are simulated there; LLM points come from saved runs.

**Checks before committing:** `python3 tests/check_basics.py`, `python3 scripts/analyze.py`, look at every changed figure, build the report, and confirm every number in the text matches `summary.md`.

## 8. Remaining steps

### S11. Talk preparation (before 2026-12-03)

- Deck: https://claude.ai/artifact/5uSuZFAMCGUf7mWBh2hzkr (owner's account; 12 slides).
- **Speaker notes:** each slide's notes have a script and a timing, about 8 minutes in total. Do a timed run-through.
- **Before presenting:**
  - Reword the slide text (rule 3).
  - Fill `[Team names]` on the cover and closing slides.
- **Likely questions.** The closing slide's notes have answers to these, among others:
  - Isn't swap regret supposed to protect the buyer?
  - Is pay-your-bid unfair?
  - Are 5 seeds enough?
  - Is the half-habit just temperature noise?
  - Would a bigger model behave differently?

### S12. Hosted model (after the talk; owner's decision)

**Goal:** add a large hosted model as an extra LLM buyer, to answer "only two small open models".

**Design:**

- Add a client class to `drain/llm_buyer.py` with the same interface as `OllamaChat`: a `label` attribute and an `ask(system, user, seed) -> str` method that returns the reply text.
  - Read the API key from an environment variable. Never commit it.
  - Retry on rate-limit and server errors with backoff.
  - Hosted APIs may ignore seeds; say in the report that these runs are not exactly reproducible.
- Add `--provider ollama|<hosted>` to `scripts/run_llm.py`.
- Use current model IDs and prices from the provider's documentation.

**Cost:** one 200-round `totals` run is about 200 calls of 300–400 tokens. Five seeds against three sellers is about 3,000 calls and 1.2M input tokens. The `log` format costs about 30 times more. Get the owner's approval on the estimate first.

**Runs, cheapest first:**

1. A 20-round pilot.
2. `totals`, 200 rounds, 5 seeds, against honest, bait and pay-your-bid.
3. A bait sweep if the budget allows.

### S13. Final report (before 2026-12-17)

- **Team tasks:**
  - Reword every section.
  - Fill `[Team names]`.
  - Write the AI tool statement in Acknowledgments.
- **Checks:**
  - Every number matches `summary.md`.
  - Every figure and table is referenced.
  - Still 6–8 pages.
  - The limitations paragraph reflects S12 if it was done.
- **Corrections found while checking the talk numbers:**
  - The same seed gives every LLM buyer the same values, but not the classic buyers, which draw their own random numbers. The README says "every buyer"; LLM-to-LLM comparisons are paired, LLM-to-classic ones are not.
  - The 14B totals run against pay-your-bid has p = 0.0011 against 1/4, so "all p ≤ 0.001" (README, report, Section 5 above) should say p ≤ 0.002.
  - The 14B log runs' bid-value correlation is 0.98 to 0.99 depending on the seller.
  - With the Claude runs, "the LLMs escape the bait by not learning" holds for Qwen only. Claude learns and is drained by the bait (0.357 Haiku, 0.347 Sonnet). Report owner's gain next to seller revenue: Claude's owner gains more than Qwen's against every seller.
  - With the S16 runs, "give the agent the seller's rules" protects Claude Haiku against both sellers, Qwen 7B against bait only, and GPT-4.1 mini against neither. The report should not state it as a general fix.
- **Submit:** build the PDF, commit, push, and submit it. `report/main.pdf` is not tracked, so build it locally.

## 9. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Queue log repeats `waiting: memory a/b GB` | Not enough free memory. Close browsers and other heavy apps; the queue checks every 5 minutes. The 14B model needs 10 GB at a 4k context and 11 GB at 10k. |
| Queue log repeats `waiting: ... disk a/b GB` | Free disk space. On macOS a pending system update can take several GB. Clear caches such as `pip cache purge`; never delete result files. |
| Runs stall for hours with no error | The Mac slept (lid closed or on battery). Check with `pmset -g log \| grep Sleep`. It resumes on wake. |
| Queue stopped without `done` | Restart it with the same command; saved runs are skipped. A `stopped by a signal` line means something killed it. |
| `prompt did not fit in N tokens` | Raise `--context` or use fewer rounds. The 14B model fits in GPU memory only up to about 12k tokens on an 18 GB Mac. |
| Ollama HTTP 500 | The client retries 3 times, 30 seconds apart. Restart Ollama and rerun the same command. |
| `analyze.py` assertion "replay must give back the saved revenue" | A saved LLM file's values could not be reconstructed from its seed. Its buyer probably drew extra random numbers; record `swap_regret_per_round` in that run instead. |
| An LLM buyer shows odd numbers in `summary.md` | Two files share a buyer and seller name for different settings; see Section 7. |
