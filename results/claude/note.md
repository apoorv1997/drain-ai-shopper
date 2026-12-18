# Claude buyers

Claude Haiku 5.5 and Claude Sonnet 5.5 as LLM buyers, through the Anthropic API, against the honest, bait (free share 1/e, then 1) and pay-your-bid (reserve 0.5) sellers. This adds a hosted model to the two Qwen models, which was step S12 in `docs/PLAN.md`.

## Setup

The prompt, history format (running totals) and reply format are the same as for the Qwen totals runs. The client is `AnthropicChat` in `drain/llm_clients.py`, used through `--provider anthropic` in `scripts/run_llm.py`. Replies are constrained to `{"bid": number}` with a JSON schema, as Ollama did for Qwen. Thinking is off (`disabled` on Haiku 5.5, `between_tools` on Sonnet 5.5), so the model answers directly like the Qwen models.

Two differences from the Qwen runs. The current API rejects sampling settings, so Claude runs at its default sampling rather than temperature 0.7. The API also takes no seed, so the runs are not exactly reproducible. The value sequences are the same as in every other LLM run with the same seed (classic buyers draw their own random numbers, so theirs differ), so LLM comparisons are paired by seed.

Haiku ran 5 seeds with and without the rules shown (the `--rules` menu from the rules-shown 7B runs). Sonnet ran 3 seeds without rules, to fit the budget. That is 7,800 calls, all readable, with no refusals. API use was about $2.90: $0.45 for Haiku, $2.43 for Sonnet, and a few cents for a probe and a 60-call pilot (`pilots/`). Each process had its own spending cap (`--max-dollars`).

## Results

Seller revenue per round, T = 200, 95% intervals over seeds.

| Buyer | Seeds | Honest | Bait | Pay your bid | Bids 1.0 after bait | Utility vs bait |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | 5 | 0.257 [0.229, 0.284] | 0.357 [0.320, 0.394] | 0.256 [0.231, 0.281] | 57% | 0.036 (20% of best) |
| Claude Sonnet 5.5 | 3 | 0.251 [0.192, 0.310] | 0.347 [0.284, 0.409] | 0.257 [0.202, 0.311] | 55% | 0.047 (25% of best) |
| Claude Haiku 5.5, rules shown | 5 | 0.270 [0.242, 0.297] | 0.069 [0.051, 0.087] | 0.268 [0.242, 0.295] | 11% | 0.184 (99% of best) |
| Follow the leader (same seeds) | 5 | 0.254 | 0.385 | 0.254 | 61% | 0.045 |
| Qwen 14B, totals | 5 | 0.290 | 0.201 | 0.369 | 32% | 0.012 |

Against bait, revenue is above 1/4 for Haiku (p = 0.001) and Sonnet (p = 0.02), and above 1/4 in every seed (Haiku 0.31 to 0.385, Sonnet 0.32 to 0.37). Paired by seed, bait earns more than the honest price by 0.100 for Haiku (p = 0.0002) and 0.096 for Sonnet (p = 0.015). Against the honest and pay-your-bid sellers, both models bid exactly 0.5 in 94% to 97% of rounds where the value is at least 0.5 and never buy below value, so they pay about 1/4. Shown the rules, Haiku takes the free top bid in 99% of free rounds and keeps 0.184 of the best possible 0.185 against bait (paired change in revenue -0.288, p < 0.0001).

The classic buyers that run alongside reproduce the saved controls exactly (follow the leader against bait 0.385 over seeds 0 to 4).

## Reading

Both Claude models behave like mean-based learners. They follow the running totals: against the bait they keep bidding 1.0 after it starts to cost 1, in 55% to 57% of paid rounds, close to follow the leader's 61%, and the bait seller earns about 0.35, near the 0.368 that theory gives for follow the leader. The same use of feedback protects them against pay-your-bid. This is the opposite of the Qwen models, which mostly ignore the feedback, escape the bait and lose to pay-your-bid. So every buyer that learns only from outcomes, classic or LLM, lost to one of the two sellers. Shown the rules, Haiku escapes both sellers, as the myopic buyer does, while the Qwen 7B model shown the rules escapes only the bait. The report's recommendation to give an agent the seller's rules holds for Claude Haiku but not for Qwen 7B.

## Files and analysis

Results are in this folder, one file per seller per condition. They sit outside `results/` on purpose: `scripts/analyze.py` reads every `results/llm_*.json` and does not know these buyer names. To add them to the report, add `NAMES` entries for `llm_claude-haiku-5-5_totals`, `llm_claude-haiku-5-5_totals_rules` and `llm_claude-sonnet-5-5_totals`, then move the files up. The numbers above come from `scripts/analyze_llm_extra.py`, which rebuilds each round's value from the seed and checks it against the saved revenue.

To rerun, set `ANTHROPIC_API_KEY` and run, for example, `python3 scripts/run_llm.py --provider anthropic --model claude-haiku-5-5 --history totals --rounds 200 --seeds 5 --sellers bait:0.37 --tag haiku_bait --max-dollars 0.12 --outdir results/claude`. Add `--rules` for the rules-shown buyer. Saved runs are skipped.
