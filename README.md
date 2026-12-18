# Can a Seller Drain an AI Shopper?

CS598 Economics and Computation (Rutgers) research project.

A seller sells one item per round to a buyer who learns from past rounds. The seller can change its rules every round. Can it shape what the buyer learns and earn more than any honest price would? Theory says yes against "habit" (mean-based) learners. Because the buyer's value is private, even a learner with no swap regret for each value is not safe; the guarantee needs the stronger polytope swap regret (Mansour et al. 2022). We test where language-model buyers fall, using two sellers that exploit opposite weaknesses: one baits buyers that learn, the other charges buyers that do not.

Benchmarks for one buyer whose value is uniform on [0, 1]:

- **1/4**: the most an honest seller can earn per round (posted price 1/2, Myerson).
- **about 0.37**: what a bait-then-charge seller takes from a pure habit learner (follow the leader). It gives the top bid away for the first α of rounds, then charges 1. Revenue is α ln(1/α), largest at α = 1/e.
- **about 0.40**: what a pay-your-bid seller (any bid of 1/2 or more wins and pays the bid) takes from a buyer that bids its value. A buyer that learns bids exactly 1/2 and pays 1/4.

## For teammates taking over

- **[docs/PLAN.md](docs/PLAN.md)** has the status of every step, the full results, and the rules for this repo (commits, the course AI policy, what not to commit).
- **One experiment is unfinished:** the 14B model against bait with free shares 0.5 and 0.6 (2 of 10 runs done). PLAN Section 6 says how to restart it, run it on another machine, and what to update when it finishes.
- **To add a new seller, buyer or run,** follow the recipe in PLAN Section 7. It lists every place in the code and analysis that needs a change.
- **Before committing,** run `python3 tests/check_basics.py` and `python3 scripts/analyze.py`, and make sure each changed figure still reads.

## Results (5 seeds)

LLM buyers at 200 rounds; classic buyers at 200 rounds for the bait columns and 2000 rounds for pay-your-bid and swap regret.

| Buyer | Revenue, honest | Revenue, bait | Revenue, pay-your-bid | Swap regret vs bait (per round) |
| --- | --- | --- | --- | --- |
| Follow the leader | 0.254 | **0.385** | 0.249 | 0.003 |
| MWU, fast learning rate | 0.265 | **0.363** | 0.247 | 0.004 |
| Swap regret, fast learning rate | 0.284 | 0.254 (0.324 at 2000 rounds) | 0.242 | 0.020 |
| Swap regret, textbook rate (barely learns) | 0.283 | 0.063 | **0.349** | 0.083 |
| Bid your value (never learns) | 0.290 | 0.039 | **0.402** | 0.056 |
| Myopic (sees the rules) | 0.266 | 0.000 | 0.250 | 0 |
| Qwen 2.5 14B, running totals | 0.290 | 0.201 | **0.369** | 0.078 |
| Qwen 2.5 7B, running totals | 0.286 | 0.044 | **0.351** | 0.074 |
| Qwen 2.5 7B, full log | 0.307 | 0.000 | **0.428** | 0.089 |
| Qwen 2.5 14B, full log (100 rounds) | 0.310 | 0.004 | **0.397** | 0.106 |
| Qwen 2.5 72B, running totals | 0.265 | 0.200 | **0.292** | 0.077 |
| Claude Haiku 5.5, running totals | 0.257 | **0.357** | 0.256 | 0.060 |
| Claude Sonnet 5.5, running totals (3 seeds) | 0.251 | **0.347** | 0.257 | 0.043 |
| GPT-4.1 mini, running totals | 0.264 | **0.399** | 0.268 | 0.047 |

- **Low swap regret does not protect.** Follow the leader has almost no swap regret within each value bin against the bait, yet pays 0.36–0.39. A swap-regret learner that learns fast enough to learn at all is drained too. This matches Mansour et al. (2022): with a private value, the guarantee needs polytope swap regret.
- **The 14B model is half-baited.** It learns to bid 1.0 while that bid is free and keeps doing so in 32% of paid rounds. That is not enough for the bait seller to profit (0.201, 95% interval [0.180, 0.222]), but the buyer keeps only about 6% of the 0.185 per round a careful buyer would earn against this seller.
- **Hosted models are drained.** Claude Haiku 5.5, Claude Sonnet 5.5 and GPT-4.1 mini follow the running totals like habit learners: the bait earns 0.357, 0.347 and 0.399 from them, above 1/4 on every seed, while they pay about 1/4 to the honest and pay-your-bid sellers.
- **Ignoring feedback is not safe.** The Qwen buyers, including the 72B model, escape the bait mostly by not learning. Pay-your-bid, whose rules never change, takes 0.35–0.43 per round from the 7B and 14B buyers (p ≤ 0.002 against 1/4), while learners pay 1/4. The 14B model's average winning bid stays at 0.61 from the first 50 rounds to the last 50.
- **Every buyer that learns only from outcomes loses to one of the two sellers.** Only the myopic buyer, which sees the rules, is safe from both.
- **How the history is shown decides.** Shown running totals, the 14B model is partly baited (0.150 at 100 rounds). Shown the full log, it bids its value (correlation 0.99) and the bait seller earns 0.004. GPT-4.1 mini also escapes with the full log (0.068, against 0.358 with totals at 100 rounds), though it keeps learning.
- **No prompt-level fix protects every model.** Showing each round's rules protects Claude Haiku from both sellers (bait 0.069), Qwen 7B only from the bait, and GPT-4.1 mini from neither (0.375). Adding each bid's recent gains next to the totals helps GPT-4.1 mini only slightly (0.363 with a 3-round window).
- **No bait we tried drains the 14B model.** A shorter free phase (10%, 20%) earns 0.091 and 0.145; a lower price after the bait (0.8, 0.6) earns 0.175 and 0.152.
- **Robustness.** The half-habit survives temperature 0 (0.193). A prompt that warns about bait does not protect the model (0.222, not significantly different from 0.201).

Full tables with standard errors and tests: [results/summary.md](results/summary.md) and, for the rules-shown, Claude and OpenRouter runs, the `note.md` in each of their results folders. Figures: [figures/](figures/). Report: [report/main.tex](report/main.tex).

## Setup

You need:

- macOS or Linux, with Python 3.10 or newer (tested with 3.12)
- [Ollama](https://ollama.com) for the LLM buyers (tested with 0.18). No API key is needed; the models run locally.
- A LaTeX install with `latexmk`, but only if you want to build the report

```
git clone <this repo> && cd <repo folder>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 tests/check_basics.py        # every line should start with "ok"
```

For the LLM buyers:

```
ollama pull qwen2.5:7b               # 4.7 GB
ollama pull qwen2.5:14b              # 9.0 GB
```

**Memory.** The 14B model needs about 10 GB of free memory at a 4k-token context and about 11 GB at 10k. On an 18 GB Mac, close other heavy jobs first. A 200-round `log` prompt is about 16k tokens, which fits the 7B model but not the 14B one, so the 14B log runs use 100 rounds.

## Steps to run

Each step reads the previous step's saved results. Every command runs from the repo root.

**1. Classic buyers and the controls gate** (about 1 minute)

```
python3 scripts/run_controls.py
```

Plays every classic buyer against the honest, bait and pay-your-bid sellers at 200 and 2000 rounds with 5 seeds, then prints the gate verdict and each buyer's swap regret. The gate must pass before any LLM result is trusted: habit learners must be drained by bait, and the myopic buyer, which sees the rules, must not be. Output: `results/controls.json`.

**2. A short LLM pilot** (a few minutes)

```
python3 scripts/run_llm.py --model qwen2.5:7b --history totals --rounds 20 --seeds 1
```

Checks that Ollama answers and replies parse. The `bad` column should be 0.

**3. All LLM experiments in the report** (about 6–7 hours on an M3 Pro)

```
mkdir -p results/logs
perl -MPOSIX -e 'setsid; exec @ARGV' caffeinate -i sh scripts/run_all_llm.sh >> results/logs/run_all_llm.log 2>&1 &
```

This command starts the queue in its own session and keeps the Mac awake, so closing the terminal does not stop it. On Linux, drop `caffeinate -i`. The queue:

- waits before each step until enough memory and disk are free
- saves every run as it finishes; running it again skips saved runs and continues
- runs, in order: the 7B model with both history formats (200 rounds); the 14B model with totals, including shorter free phases of 10% and 20% (200 rounds); the 14B model with both formats (100 rounds)

Follow it with `tail -f results/logs/run_all_llm.log`.

**4. Robustness checks on the 14B model** (about 4.5 hours)

```
perl -MPOSIX -e 'setsid; exec @ARGV' caffeinate -i sh scripts/run_robustness.sh >> results/logs/run_robustness.log 2>&1 &
```

Waits for step 3 to finish, then runs three checks:

- a bait seller that charges 0.6 or 0.8 instead of 1 after the free phase
- temperature 0 (no sampling noise)
- a prompt that warns about sellers who build a habit and then raise the price

**4b. Pay-your-bid and longer free phases** (about 3 hours)

```
perl -MPOSIX -e 'setsid; exec @ARGV' caffeinate -i sh scripts/run_new_sellers.sh >> results/logs/run_new_sellers.log 2>&1 &
```

Runs every LLM buyer against pay-your-bid with reserve 0.5, then the 14B model against bait with free shares 0.5 and 0.6. Everything except the free-share runs is done; the queue skips saved runs and runs only what is missing. Keep the Mac plugged in with the lid open: `caffeinate -i` stops idle sleep, not lid-close sleep.

**5. Tables and figures** (about 1 minute)

```
python3 scripts/analyze.py
```

Writes:

- `results/summary.md`, including 95% intervals and tests against bait
- `figures/*.pdf` and `figures/*.png`, and larger-text copies in `figures/slides/`

Experiments that have not run yet are skipped.

**6. The report**

```
cd report && latexmk -pdf main.tex
```

### Running one experiment by hand

```
python3 scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096 \
    --sellers honest,bait:0.37,bait:0.37:0.6 --temperature 0.7 --tag mytag
```

| Option | Meaning |
| --- | --- |
| `--history` | `totals` (per value range, the total gain each bid would have earned), `log` (every past round), or `both` |
| `--sellers` | `honest` = posted price 0.5; `bait:A` = top bid free for the first A of rounds, then 1; `bait:A:P` = then P (`bait:0.37` means 1/e); `paybid:R` = any bid of at least R wins and pays the bid |
| `--context` | Model context window in tokens. The run stops with an error if a prompt fills it, because Ollama would otherwise cut the prompt without saying so. |
| `--warned` | Adds the bait warning to the prompt |
| `--tag` | Added to the output file name |

Results go to `results/llm_<model>_<history>_T<rounds>_s<seeds>[_<tag>].json`. Each file has one entry per run with the seller, buyer, seed, revenue, utility, the bid in every round, and the model's raw replies. The same seed gives every buyer the same sequence of values.

## How the simulation works

- **Each round:** the buyer draws a private value v ~ U[0, 1] and picks one of 11 bids, 0.0 to 1.0. The seller's menu, hidden from the buyer, sets each bid's chance of winning and its price. If the buyer wins at price p, it gains v − p. Otherwise it gains 0.
- **Feedback:** after each round the buyer is told what every bid would have gained (full feedback). Learners keep separate statistics for each of 10 value ranges.
- **Sellers:**
  - `FixedPrice(0.5)`: the honest benchmark.
  - `BaitThenCharge(α, p)`: only the top bid can win; it is free for the first α of rounds, then costs p (1 by default).
  - `PayYourBid(r)`: any bid of at least r wins, and the buyer pays its bid.
- **Classic buyers:**
  - follow the leader
  - multiplicative weights (textbook and 16× learning rate)
  - Blum–Mansour swap regret (textbook and 16× learning rate)
  - a myopic buyer that sees the menu
  - bid-your-value, which never learns
- **LLM buyer:** sends the history to the model with a fixed system prompt and asks for JSON `{"bid": ...}`. An unreadable reply counts as not buying.

## Layout

| Path | What it does |
| --- | --- |
| `drain/market.py` | Bid choices, value ranges, and the per-round menu |
| `drain/sellers.py` | `FixedPrice`, `BaitThenCharge` and `PayYourBid`, built from a command-line spec or a saved run's name |
| `drain/buyers.py` | Classic buyers |
| `drain/llm_buyer.py` | The LLM buyer: its prompt and history formats, reply parsing, and the values it saw, replayed from a seed |
| `drain/llm_clients.py` | Model clients: Ollama (local), and Anthropic and OpenRouter with a spending cap per process |
| `drain/run.py` | Plays one seller against one buyer; records revenue, utility, bids, a habit (mean-based) score and swap regret within value bins |
| `scripts/run_controls.py` | Classic buyers and the controls gate |
| `scripts/run_llm.py` | One LLM experiment, next to classic buyers on the same seeds |
| `scripts/run_all_llm.sh` | Queue: every LLM experiment in the report |
| `scripts/run_robustness.sh` | Queue: robustness checks on the 14B model |
| `scripts/run_new_sellers.sh` | Queue: pay-your-bid for every LLM buyer, and longer free phases for the 14B model |
| `scripts/analyze.py` | Summary, tests, LaTeX tables and figures |
| `scripts/analyze_llm_extra.py` | Per-seller summaries and paired tests for every LLM run, including the folders below |
| `tests/check_basics.py` | Checks against hand-computed numbers |
| `results/` | Saved runs (`*.json`), `summary.md`, queue logs in `logs/` (not tracked) |
| `results/rules_shown/`, `results/claude/`, `results/more_llms/` | LLM runs that `analyze.py` does not read: rules shown, Claude models, and the OpenRouter models; each has a `note.md` |
| `figures/` | Report figures; `figures/slides/` has larger-text copies |
| `report/` | The final report: `main.tex`, `refs.bib`, and the figures it uses in `report/figures/` |
| `docs/PLAN.md` | Step-by-step plan, status, and handoff notes |

## Troubleshooting

- **Queue log says `waiting: memory ...`.** The queue waits until macOS reports enough free memory. Close heavy apps or jobs, and it starts within 5 minutes.
- **`prompt did not fit in N tokens`.** Raise `--context`, or use fewer rounds with the `log` format.
- **Ollama returns HTTP 500.** The client tries each request up to 3 times, 30 seconds apart. If it still fails, restart Ollama and rerun the same command; saved runs are skipped.
- **A run stalls for hours with no error.** The Mac went to sleep. `caffeinate -i` stops idle sleep but not lid-close sleep, so keep it plugged in with the lid open. The run continues on wake.
- **Queue log says `waiting: ... disk ...`.** Free some disk space; a pending macOS update can take several GB. Never delete files in `results/`.
- More cases are in [docs/PLAN.md](docs/PLAN.md), Section 9.

## References

- Braverman, Mao, Schneider, Weinberg. *Selling to a No-Regret Buyer*. EC 2018.
- Deng, Schneider, Sivan. *Strategizing against No-regret Learners*. NeurIPS 2019.
- Mansour, Mohri, Schneider, Sivan. *Strategizing against Learners in Bayesian Games*. COLT 2022.
- Blum, Mansour. *From External to Internal Regret*. JMLR 2007.
- Arora, Hazan, Kale. *The Multiplicative Weights Update Method*. Theory of Computing 2012.
- Myerson. *Optimal Auction Design*. Mathematics of Operations Research 1981.
- Park, Liu, Ozdaglar, Zhang. *Do LLM Agents Have Regret?* arXiv:2403.16843, 2024.
- Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115, 2024.
