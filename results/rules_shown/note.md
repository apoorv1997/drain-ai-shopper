# LLM buyer shown the rules

The report recommends giving an AI buyer the seller's rules, because the myopic classic buyer, which sees each round's menu, is the only buyer safe from both the bait and pay-your-bid sellers. No LLM had been shown the rules, so this run tests that recommendation directly.

## Setup

The buyer is Qwen 2.5 7B with the running-totals history, exactly as in the existing 7B totals runs, with one change: each round's menu is shown before it bids, one line per bid ("0.5: you get the item and pay 0.50", "0.4: you do not get the item"), and the system prompt says the current round's rules are shown and may change between rounds. The code change is a `--rules` flag in `scripts/run_llm.py` (buyer name suffix `_rules`), and `tests/check_basics.py` has a new check that the menu reaches the prompt.

Each run had 200 rounds, used seeds 0 to 4, ran at temperature 0.7 with a 4096-token context, and faced the honest, bait (free share 1/e, then 1) and pay-your-bid (reserve 0.5) sellers. That is 3,000 LLM calls, and every reply was readable. The seeds give the same value sequence as the existing 7B runs, so the comparison is paired by seed. The three sellers ran as parallel processes, so the results are in three files: `results/rules_shown/llm_qwen2.5-7b_totals_T200_s5_rules_{honest,bait,paybid}.json`.

## Results

Per-round averages over 5 seeds, with 95% intervals over seeds for the rules-shown buyer. "Without rules" is the existing 7B totals run and "Myopic" is the classic buyer that sees the menu, both at T = 200.

| Seller | Revenue, rules shown | Revenue, without rules | Revenue, myopic | Utility, rules shown | Utility, without rules | Utility, myopic |
| --- | --- | --- | --- | --- | --- | --- |
| Honest (price 0.5) | 0.280 [0.250, 0.310] | 0.286 | 0.266 | 0.134 [0.115, 0.153] | 0.133 | 0.134 |
| Bait then charge | 0.121 [0.097, 0.145] | 0.044 | 0.000 | 0.133 [0.114, 0.153] | 0.021 | 0.195 |
| Pay-your-bid | 0.445 [0.431, 0.458] | 0.351 | 0.266 | 0.036 [0.001, 0.071] | 0.072 | 0.134 |

Paired by seed, showing the rules raises bait revenue by 0.077 [0.055, 0.099] (p = 0.0006) and pay-your-bid revenue by 0.094 [0.073, 0.115] (p = 0.0002), and leaves honest revenue unchanged (-0.007, p = 0.15).

Against bait, the rules-shown buyer takes the free top bid in 72% of free rounds (8% without rules) and bids 1.0 in 19% of paid rounds (7% without rules). It keeps 0.133 per round, 72% of the 0.185 a careful buyer could earn, against 11% without rules. The paid-round 1.0 bids are pure losses, since the menu says that bid costs 1.00; they cluster at values 0.5 to 0.6 (60% of those rounds) and 0.8 to 0.9 (57%).

Against pay-your-bid, the buyer learns the right bid when its value is at least 0.5: it bids exactly 0.5 in 91% of those rounds (62% without rules), and its mean winning bid falls from 0.58 to 0.52. But it also buys in 71% of rounds where its value is below 0.5 (16% without rules), paying 0.5 for an item worth less, so the seller earns more than before. This is erratic rather than a strategy: it buys in 78% to 88% of rounds with values 0.0 to 0.3, in 6% at 0.3 to 0.4, and in 98% at 0.4 to 0.5, and the rate does not fall over the 200 rounds. Against the honest seller, where a bid of 0.5 has exactly the same consequence, the same buyer buys in only 7% of low-value rounds.

## Verdict

This is a clean result, and it qualifies the report's recommendation rather than supporting it. Every run had readable replies, the intervals are tight, all 5 seeds agree in direction for both sellers (pay-your-bid revenue per seed is 0.435 to 0.463), and both paired differences are far larger than the machine-to-machine difference below. Being shown the rules protects the 7B model from the bait: it takes the free rounds and mostly stops after, so the bait seller earns 0.121, well below 1/4. It does not protect it from pay-your-bid. The model now shades its bid to the reserve, but it buys at a loss so often that the seller earns 0.445, more than from the same model without rules and far above the 0.266 the myopic buyer pays. Even with the price on screen, it bids 1.0 at a price of 1.00 in a fifth of the paid bait rounds. Knowing the rules is not enough: a small model also has to compare price with value, and it does not do this reliably. The finding covers one small model, one prompt and one menu wording; a larger model might use the rules correctly, which is a natural next test.

## Machine difference

These runs used a Windows laptop with an RTX 4060 (8 GB) and Ollama 0.40.19. The existing 7B runs used the teammate's Mac with Ollama 0.18. The classic buyers, which run alongside each LLM run, reproduced the saved numbers exactly. To check the LLM side, seed 0 of the plain 7B totals buyer (no rules) was rerun here (`results/rules_shown/llm_qwen2.5-7b_totals_T200_s1_hwcheck_windows.json`): bait revenue 0.065 against 0.055 on the Mac for the same seed, and pay-your-bid 0.375 against 0.379. The gap is about 0.01, much smaller than the effects above. `results/pilots/llm_qwen2.5-7b_totals_T20_s1_rules_pilot.json` is a 20-round pilot and is not part of the result.

## Analysis pipeline

These files sit in `results/rules_shown/` on purpose. `scripts/analyze.py` reads every `results/llm_*.json`, and with them there it stops with a `KeyError`, because `llm_qwen2.5-7b_totals_rules` is not in `NAMES`. The hardware-check file is a worse case: it has the same buyer name as the Mac runs, so it would silently replace the Mac seed 0 in the tracked summary. Kept in the subfolder, `analyze.py` gives the same tables and summary numbers as before (checked on a copy of the repo). To add the rules runs to the report, move the three `_rules_` files up into `results/`, add a `NAMES` entry such as "Qwen 7B, totals, rules shown", and add a row where they belong. Leave the hardware-check file out.

On Windows, run `analyze.py` with `PYTHONUTF8=1`. Without it the `±` in `summary.md` is written in the Windows code page, and git shows the file as changed even though the numbers are the same.

The numbers above come from `scripts/analyze_llm_extra.py`, which rebuilds each round's value from the seed and checks it against the saved revenue.
