# Can a Seller Drain an AI Shopper?

CS598 project. A seller changes its rules every round; a buyer learns from past rounds.
We measure how much the seller can take, against two benchmarks for one buyer with value uniform on [0, 1]:

- **1/4** — the best honest seller (posted price 1/2, Myerson)
- **about 0.37** — bait-then-charge against a pure habit learner (follow the leader)

## Results so far (T = 200, 5 seeds)

| Buyer | Revenue, honest | Revenue, bait | Buyer utility, honest → bait |
| --- | --- | --- | --- |
| Follow the leader | 0.254 | 0.385 | 0.128 → 0.045 |
| MWU (fast) | 0.265 | 0.363 | 0.122 → 0.055 |
| Qwen 2.5 14B, totals history | 0.290 | 0.201 | 0.136 → 0.012 |
| Swap regret | 0.283 | 0.063 | 0.010 → −0.007 |
| Bid your value | 0.290 | 0.039 | 0.133 → 0.019 |

Habit learners are drained; the 14B model is half-baited: the seller does not profit, but the buyer keeps only about 9% of its utility.
Full tables with standard errors: `results/summary.md`. Figures: `figures/`. Report draft: `report/main.tex`.

## Layout

| Path | What it does |
| --- | --- |
| `drain/market.py` | Bid choices, value bins, and the per-round menu (win chance and price for each bid) |
| `drain/sellers.py` | `FixedPrice` (honest) and `BaitThenCharge` (top bid free, then costs 1) |
| `drain/buyers.py` | Habit learners (`MWU`, `MWUFast`, `FollowTheLeader`), careful learners (`SwapRegret`, `MyopicBestResponse`), no-learning baseline (`BidYourValue`) |
| `drain/llm_buyer.py` | A buyer that asks a language model for its bid; history shown as `totals` or a full `log` |
| `drain/run.py` | Plays one seller against one buyer and records revenue, buyer utility and the mean-based score |
| `scripts/run_controls.py` | Runs every pair over 5 seeds at T = 200 and 2000, prints the table and the gate verdict |
| `scripts/run_llm.py` | Runs an LLM buyer against chosen sellers, next to classic buyers on the same seeds |
| `scripts/run_all_llm.sh` | Every LLM experiment in the report, in order |
| `scripts/analyze.py` | Summary tables (`results/summary.md`) and figures (`figures/`) |
| `tests/check_basics.py` | Checks against hand-computed numbers |

## Run

```
pip install -r requirements.txt
python3 tests/check_basics.py
python3 scripts/run_controls.py
```

Results are saved to `results/controls.json`.

LLM buyer (local model through [Ollama](https://ollama.com), no API key needed):

```
ollama pull qwen2.5:7b && ollama pull qwen2.5:14b
python3 scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096
```

`scripts/run_all_llm.sh` runs every LLM experiment in the report (about 5 hours on an M3 Pro).
A 200-round `log` prompt is about 16k tokens. The buyer stops if Ollama reports that a prompt filled the whole context window, since Ollama would otherwise cut the start of the prompt without saying so.

Tables and figures:

```
python3 scripts/analyze.py
```

writes `results/summary.md` and `figures/*.pdf` / `*.png`.

## Controls gate (must pass before any LLM run)

- Habit learners are drained: bait revenue is clearly above both 1/4 and what the honest price earns from the same buyer.
- Careful learners are protected: bait revenue stays at or below 1/4.

