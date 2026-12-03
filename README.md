# Can a Seller Drain an AI Shopper?

CS598 Economics and Computation (Rutgers) research project.

A seller sells one item per round to a buyer who learns from past rounds. The seller can change its rules every round. Can it shape what the buyer learns and earn more than any honest price would? Theory says yes against "habit" (mean-based) learners. Because the buyer's value is private, even a learner with no swap regret for each value is not safe; the guarantee needs the stronger polytope swap regret (Mansour et al. 2022). We test where language-model buyers fall, using two sellers that exploit opposite weaknesses: one baits buyers that learn, the other charges buyers that do not.

Benchmarks for one buyer whose value is uniform on [0, 1]:

- **1/4**: the most an honest seller can earn per round (posted price 1/2, Myerson).
- **about 0.37**: what a bait-then-charge seller takes from a pure habit learner (follow the leader). It gives the top bid away for the first α of rounds, then charges 1. Revenue is α ln(1/α), largest at α = 1/e.

The plan, the status of each step and what is left to do are in [docs/PLAN.md](docs/PLAN.md).

## Results (200 rounds, 5 seeds)

| Buyer | Revenue, honest | Revenue, bait | Buyer utility, bait | Bids 1.0 after bait |
| --- | --- | --- | --- | --- |
| Follow the leader | 0.254 | **0.385** | 0.045 | 61% |
| MWU, fast learning rate | 0.265 | **0.363** | 0.055 | 58% |
| Swap regret | 0.283 | 0.063 | −0.007 | 10% |
| Bid your value (never learns) | 0.290 | 0.039 | 0.019 | 6% |
| Qwen 2.5 14B, running totals | 0.290 | 0.201 | 0.012 | 32% |
| Qwen 2.5 7B, running totals | 0.286 | 0.044 | 0.021 | 7% |
| Qwen 2.5 7B, full log | 0.307 | 0.000 | 0.002 | 0% |

- **The theory holds in simulation.** Habit learners are drained, close to the predicted 0.368, and the swap-regret learner is protected.
- **The 14B model is half-baited.** It learns to bid 1.0 while that bid is free and keeps doing so in 32% of paid rounds. That is not enough for the seller to profit (0.201, 95% interval [0.180, 0.222]), but the buyer keeps only about 6% of the 0.185 per round a careful buyer would earn against this seller.
- **The 7B model ignores feedback.** Its bids track its value (correlation 0.92–0.97), so the bait never catches it, and it gains nothing from the free rounds either.
- **How the history is shown decides.** Shown running totals, the 14B model is partly baited (0.150 at 100 rounds). Shown the full log, it bids its value (correlation 0.99) and the seller earns 0.004.
- **No bait of this form drains the 14B model.** A shorter free phase (10%, 20%) earns 0.091 and 0.145; a lower price after the bait (0.8, 0.6) earns 0.175 and 0.152.
- **Robustness.** The half-habit survives temperature 0 (0.193). A prompt that warns about bait does not protect the model (0.222, not significantly different from 0.201).

Full tables with standard errors and tests: [results/summary.md](results/summary.md). Figures: [figures/](figures/). Report: [report/main.tex](report/main.tex).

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

Plays every classic buyer against the honest and bait sellers at 200 and 2000 rounds with 5 seeds, then prints the gate verdict. The gate must pass before any LLM result is trusted: habit learners must be drained, and careful learners must stay at or below 1/4. Output: `results/controls.json`.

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

**5. Tables and figures** (about 1 minute)

```
python3 scripts/analyze.py
```

Writes:

- `results/summary.md`, including 95% intervals and tests against bait
- `figures/*.pdf` and `figures/*.png` for the report, and larger-text copies in `figures/slides/`
- `report/table_*.tex`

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
| `--sellers` | `honest` = posted price 0.5; `bait:A` = top bid free for the first A of rounds, then 1; `bait:A:P` = then P. `bait:0.37` means 1/e. |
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
- **Classic buyers:**
  - follow the leader
  - multiplicative weights (textbook and 16× learning rate)
  - Blum–Mansour swap regret
  - a myopic buyer that sees the menu
  - bid-your-value, which never learns
- **LLM buyer:** sends the history to the model with a fixed system prompt and asks for JSON `{"bid": ...}`. An unreadable reply counts as not buying.

## Layout

| Path | What it does |
| --- | --- |
| `drain/market.py` | Bid choices, value ranges, and the per-round menu |
| `drain/sellers.py` | `FixedPrice` and `BaitThenCharge` |
| `drain/buyers.py` | Classic buyers |
| `drain/llm_buyer.py` | The LLM buyer, its prompt, reply parsing, and the Ollama client |
| `drain/run.py` | Plays one seller against one buyer; records revenue, utility, bids and a habit (mean-based) score |
| `scripts/run_controls.py` | Classic buyers and the controls gate |
| `scripts/run_llm.py` | One LLM experiment, next to classic buyers on the same seeds |
| `scripts/run_all_llm.sh` | Queue: every LLM experiment in the report |
| `scripts/run_robustness.sh` | Queue: robustness checks on the 14B model |
| `scripts/analyze.py` | Summary, tests, LaTeX tables and figures |
| `tests/check_basics.py` | Checks against hand-computed numbers |
| `results/` | Saved runs (`*.json`), `summary.md`, queue logs in `logs/` (not tracked) |
| `figures/` | Report figures; `figures/slides/` has larger-text copies |
| `report/` | LaTeX report (`main.tex`, `refs.bib`, generated `table_*.tex`) |
| `docs/PLAN.md` | Step-by-step plan, status, and handoff notes |

## Troubleshooting

- **Queue log says `waiting: memory ...`.** The queue waits until macOS reports enough free memory. Close heavy apps or jobs, and it starts within 5 minutes.
- **`prompt did not fit in N tokens`.** Raise `--context`, or use fewer rounds with the `log` format.
- **Ollama returns HTTP 500.** The client tries each request up to 3 times, 30 seconds apart. If it still fails, restart Ollama and rerun the same command; saved runs are skipped.

## References

- Braverman, Mao, Schneider, Weinberg. *Selling to a No-Regret Buyer*. EC 2018.
- Deng, Schneider, Sivan. *Strategizing against No-regret Learners*. NeurIPS 2019.
- Blum, Mansour. *From External to Internal Regret*. JMLR 2007.
- Arora, Hazan, Kale. *The Multiplicative Weights Update Method*. Theory of Computing 2012.
- Myerson. *Optimal Auction Design*. Mathematics of Operations Research 1981.
- Park, Liu, Ozdaglar, Zhang. *Do LLM Agents Have Regret?* arXiv:2403.16843, 2024.
- Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115, 2024.
