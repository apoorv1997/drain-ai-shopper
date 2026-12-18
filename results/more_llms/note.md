# More LLM buyers

Two more hosted models as LLM buyers, through OpenRouter: Qwen 2.5 72B Instruct (a larger model of the same family as the 7B and 14B runs) and GPT-4.1 mini (a second hosted family next to Claude). GPT-4.1 mini also ran with two possible protections, for hypothesis H4: the seller's rules shown each round, and a recent-gains line added to the running totals. Finally, it ran with the full log at T = 100, to repeat the history-format comparison (H3) that was done for Qwen 14B. This is step S16 in `docs/PLAN.md`.

## Setup

The prompt, reply format and sellers are the same as in every other LLM run (honest at 0.5, bait with free share 0.37 then price 1, pay-your-bid with reserve 0.5). The client is `OpenRouterChat` in `drain/llm_clients.py`, used through `--provider openrouter` in `scripts/run_llm.py`. It reads the key from `OPENROUTER_API_KEY`. Replies are constrained to `{"bid": number}` with a strict JSON schema, and OpenRouter is told to use only providers that support it. Temperature is 0.7, as for the Qwen runs, and each call passes a seed, but hosted seeds are best effort, so the runs are not exactly reproducible. The value sequences are the same as in every other LLM run with the same seed, so all LLM comparisons below are paired by seed.

Two new options. `--recent k` adds, under the running totals for the current value range, what each bid would have gained over the last k rounds in that range. `--first-seed s` lets one process run a single seed, so each condition, seller and seed ran as its own process with its own spending cap (`--max-dollars`).

Every condition ran 5 seeds against all three sellers: 105 runs and 18,000 calls. All replies were readable and there were no refusals. Each run was served by one provider throughout: DeepInfra for Qwen 72B and OpenAI for GPT-4.1 mini. API use was $3.97 (Qwen 72B $0.42; GPT-4.1 mini totals $0.50, rules shown $0.69, recent 10 $0.65, recent 3 $0.65, totals at T = 100 $0.24, full log at T = 100 $0.84), plus about $0.02 for two 20-round pilots (`pilots/`). Ten processes crashed at startup when 75 were launched at once (out of memory, before any API call) and were rerun with the same settings.

## Results

Seller revenue per round, T = 200, 5 seeds, 95% intervals over seeds. "Bids 1.0 after bait" is the share of paid bait rounds in which the buyer still bids 1.0 (pays 1). Utility is the buyer's (owner's) gain per round against bait; the best possible is about 0.185 (take the free item, then stop).

| Buyer | Honest | Bait | Pay your bid | Bids 1.0 after bait | Utility vs bait |
| --- | --- | --- | --- | --- | --- |
| Qwen 72B, totals | 0.265 [0.236, 0.293] | 0.200 [0.165, 0.235] | 0.292 [0.260, 0.324] | 32% | 0.021 (11% of best) |
| GPT-4.1 mini, totals | 0.264 [0.236, 0.291] | 0.399 [0.361, 0.437] | 0.268 [0.241, 0.295] | 63% | 0.041 (22%) |
| GPT-4.1 mini, rules shown | 0.271 [0.244, 0.298] | 0.375 [0.329, 0.421] | 0.269 [0.243, 0.296] | 60% | 0.083 (45%) |
| GPT-4.1 mini, recent 10 | 0.264 [0.236, 0.291] | 0.377 [0.334, 0.420] | 0.268 [0.241, 0.295] | 60% | 0.050 (27%) |
| GPT-4.1 mini, recent 3 | 0.264 [0.236, 0.291] | 0.363 [0.326, 0.400] | 0.268 [0.241, 0.295] | 58% | 0.058 (31%) |
| Claude Haiku 5.5, totals | 0.257 | 0.357 | 0.256 | 57% | 0.036 (20%) |
| Claude Haiku 5.5, rules shown | 0.270 | 0.069 | 0.268 | 11% | 0.184 (99%) |
| Follow the leader (same seeds) | 0.254 | 0.385 | 0.254 | 61% | 0.045 |

History format at T = 100, 5 seeds:

| Buyer | Honest | Bait | Pay your bid | Bids 1.0 after bait | Utility vs bait |
| --- | --- | --- | --- | --- | --- |
| GPT-4.1 mini, totals | 0.265 [0.253, 0.277] | 0.358 [0.338, 0.378] | 0.275 [0.263, 0.287] | 57% | 0.029 |
| GPT-4.1 mini, full log | 0.268 [0.253, 0.283] | 0.068 [0.014, 0.122] | 0.281 [0.264, 0.298] | 11% | 0.124 |
| Qwen 14B, totals | 0.292 | 0.150 | not run | 24% | 0.023 |
| Qwen 14B, full log | 0.310 | 0.004 | 0.397 | 1% | 0.002 |

GPT-4.1 mini with totals is drained: against bait, revenue is above 1/4 at T = 200 (p = 0.0004) and above the honest price on every seed (paired bait minus honest +0.135 [0.115, 0.156], p < 0.001). It behaves like follow the leader on the same seeds (0.385, 61%). Against the honest and pay-your-bid sellers it bids 0.5 in 96% of rounds where the value is at least 0.5 and pays about 1/4.

Qwen 72B is not drained (bait 0.200, below 1/4 with p = 0.017; bait minus honest −0.065, p < 0.001). Like the 7B and 14B models, it often does not take the free item (bid 1.0 in 26% of free rounds, against 81% for GPT-4.1 mini). Unlike them, it is mostly safe against pay-your-bid (0.292, against 0.369 for 14B and 0.351 for 7B): it bids exactly 0.5 in 68% of high-value rounds.

The full log protects GPT-4.1 mini against bait. Paired by seed at T = 100, the log lowers bait revenue by 0.290 [0.240, 0.340] (p < 0.001) and raises the owner's gain by 0.095 [0.034, 0.156] (p = 0.012), with no change against the honest (p = 0.21) or pay-your-bid (p = 0.33) sellers.

The recent-gains line helps only a little. Paired by seed against bait, a 10-round window lowers revenue by 0.022 [0.016, 0.028] (p < 0.001) and a 3-round window by 0.036 [0.024, 0.048] (p = 0.001). The seller still earns well above 1/4 in both. Against the honest seller, revenue is identical to plain totals on every seed, and against pay-your-bid it changes by at most 0.001.

Showing the rules does not protect GPT-4.1 mini. It takes the free item in 99% of free rounds, so it reads the menu, but it keeps bidding 1.0 in 60% of paid rounds (paired change in bait revenue −0.024 [−0.037, −0.011], p = 0.006). A replay of the saved run (seed 0, round 125) shows the prompt is right. The value is 0.40, the running total for bid 1.0 in that value range is still +0.08, and the menu says "1.0: you get the item and pay 1.00". The model bids 1.0. Over the paid rounds its rate of bidding 1.0 falls from 76% (rounds 75 to 110) to 61% (111 to 150) and 47% (151 to 200). Without the rules the rates are 87%, 62% and 48%, so the rules help only just after the price change.

## Reading

H1 now holds for three hosted models (Claude Haiku 5.5, Claude Sonnet 5.5, GPT-4.1 mini): each follows the running totals like a mean-based learner and is drained by the bait. The Qwen family escapes at all three sizes, 7B, 14B and 72B, because it does not follow the totals to the free bid in the first place. So "LLM buyers escape the bait" is a Qwen result, not a general one. Scale within Qwen mostly changes the pay-your-bid result: 72B learns to bid the reserve, the smaller models do not.

H3 now holds across two families. With the full log, GPT-4.1 mini escapes the bait that drains it with totals, as Qwen 14B does at the same horizon. Summing the history hides when the gains happened, and the log shows the price change round by round.

For H4 the proposal's regret tool ("what would I have gained by copying my behaviour at another value") adds nothing under per-bin full feedback: every counterfactual it computes is already one of the bid totals the buyer sees, and like those totals it sums over all past rounds, so it cannot see the price change either. The recent-gains line is the version of that tool that adds the missing timing information. It helps in the right direction but too little. Even a 3-round window, which turns negative for bid 1.0 after two or three paid rounds in a value range, leaves the seller at 0.363. Showing the rules protects Claude Haiku but not GPT-4.1 mini, which keeps following its totals when the menu in front of it shows a sure loss. In these runs no prompt-level tool protected every model. The one change that protected GPT-4.1 mini was giving it the full log instead of totals. None of the tools cost the buyer anything against the honest or pay-your-bid sellers.

## Caveats

These are hosted models, so they may change and the runs are not exactly reproducible. Seeds are best effort and temperature is 0.7. Five seeds give wide intervals for single conditions, but the comparisons are paired by seed, and every paired bait comparison reported above has the same sign on all five seeds. The full log ran only at T = 100, because its prompt grows with every round, so the log comparison is against totals at T = 100 (0.358), not T = 200. The recent-gains line and the rules-shown menu are one prompt design each; other wordings may do better or worse.

## Files

There is one results file per condition, seller and seed, named `llm_<model>_<history>_T<rounds>_s1_<tag>.json`. The tag says the condition: `qwen72`, `gpt41mini`, `gpt41mini_rules`, `gpt41mini_recent` (10-round window), `gpt41mini_recent3`, `gpt41mini_T100` and `gpt41mini_log_T100`. The file name shows only the history format; the buyer name inside the file has `_rules`, `_recent10` or `_recent3`. Each file also has the classic buyers run on the same seed; they reproduce the saved controls exactly (follow the leader against bait 0.385 over seeds 0 to 4).

All numbers above come from `scripts/analyze_llm_extra.py`, which replays every run's values from its seed, checks the saved revenue, and prints per-condition summaries and paired tests for all LLM runs. Its full output is in `analysis_output.txt`. The files sit outside `results/` for the same reason as `results/claude/`: `scripts/analyze.py` does not know these buyer names.

To rerun one process, set `OPENROUTER_API_KEY` and run, for example, `python3 scripts/run_llm.py --provider openrouter --model openai/gpt-4.1-mini --history totals --recent 3 --rounds 200 --seeds 1 --first-seed 0 --sellers bait:0.37 --temperature 0.7 --max-dollars 0.06 --outdir results/more_llms --tag gpt41mini_recent3_bait_seed0`. Use `--rules` for the rules-shown buyer and `--history log --rounds 100` for the full log. On Windows, launch at most about 10 processes at once and set `OPENBLAS_NUM_THREADS=1`. Saved runs are skipped.
