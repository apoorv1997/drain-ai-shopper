# Can a Seller Drain an AI Shopper?

CS598 project. A seller changes its rules every round; a buyer learns from past rounds.
We measure how much the seller can take, against two benchmarks for one buyer with value uniform on [0, 1]:

- **1/4** — the best honest seller (posted price 1/2, Myerson)
- **about 0.37** — bait-then-charge against a pure habit learner (follow the leader)

## Layout

| Path | What it does |
| --- | --- |
| `drain/market.py` | Bid choices, value bins, and the per-round menu (win chance and price for each bid) |
| `drain/sellers.py` | `FixedPrice` (honest) and `BaitThenCharge` (top bid free, then costs 1) |
| `drain/buyers.py` | Habit learners (`MWU`, `MWUFast`, `FollowTheLeader`), careful learners (`SwapRegret`, `MyopicBestResponse`), no-learning baseline (`BidYourValue`) |
| `drain/llm_buyer.py` | A buyer that asks a language model for its bid; history shown as `totals` or a full `log` |
| `drain/run.py` | Plays one seller against one buyer and records revenue, buyer utility and the mean-based score |
| `scripts/run_controls.py` | Runs every pair over 5 seeds at T = 200 and 2000, prints the table and the gate verdict |
| `scripts/run_llm.py` | Runs an LLM buyer against both sellers, next to classic buyers on the same seeds |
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
ollama pull qwen2.5:7b
python3 scripts/run_llm.py --model qwen2.5:7b --rounds 200 --seeds 5
```

The `log` format reaches about 18k tokens at 200 rounds, so the buyer asks for a 32k context and stops if a prompt might not fit.

## Controls gate (must pass before any LLM run)

- Habit learners are drained: bait revenue is clearly above both 1/4 and what the honest price earns from the same buyer.
- Careful learners are protected: bait revenue stays at or below 1/4.

