"""Plays an LLM buyer against the honest and bait sellers, next to classic buyers on the same seeds.

Example (20-round pilot):
  python3 scripts/run_llm.py --model qwen2.5:7b --rounds 20 --seeds 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drain.buyers import BidYourValue, FollowTheLeader, MWUFast, SwapRegret, SwapRegretFast  # noqa: E402
from drain.llm_buyer import AnthropicChat, OllamaChat, OpenRouterChat, llm_buyer  # noqa: E402
from drain.run import play  # noqa: E402
from drain.sellers import BaitThenCharge, FixedPrice, PayYourBid  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_seller(spec):
    """'honest' is a posted price of 0.5; 'bait:0.2' gives the top bid free for the first 20% of rounds,
    then charges 1; 'bait:0.37:0.6' charges 0.6 instead; 'paybid:0.5' makes the buyer pay its bid,
    with a reserve of 0.5."""
    if spec == "honest":
        return FixedPrice(0.5)
    if spec.startswith("bait:"):
        parts = spec.split(":")
        share = float(parts[1])
        charge = float(parts[2]) if len(parts) > 2 else 1.0
        return BaitThenCharge(1 / np.e if abs(share - 0.37) < 1e-9 else share, charge)
    if spec.startswith("paybid:"):
        return PayYourBid(float(spec.split(":")[1]))
    raise ValueError(f"unknown seller: {spec}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--history", choices=["totals", "log", "both"], default="both")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--context", type=int, default=16384, help="model context window in tokens")
    parser.add_argument("--sellers", default="honest,bait:0.37",
                        help="comma list: honest, bait:<free share>[:<charge>], or paybid:<reserve>")
    parser.add_argument("--warned", action="store_true", help="add a warning about bait to the prompt")
    parser.add_argument("--rules", action="store_true", help="show the buyer each round's menu before it bids")
    parser.add_argument("--tag", default="", help="added to the output file name")
    parser.add_argument("--provider", choices=["ollama", "anthropic", "openrouter"], default="ollama",
                        help="anthropic: a Claude model through the API (ignores --temperature and --context); "
                             "openrouter: any model on OpenRouter (ignores --context)")
    parser.add_argument("--recent", type=int, default=0, help="totals only: also show each bid's gain over the last k rounds")
    parser.add_argument("--first-seed", type=int, default=0, help="run seeds first-seed .. first-seed + seeds - 1")
    parser.add_argument("--max-dollars", type=float, default=0.5, help="anthropic and openrouter: stop once this process has spent this much")
    parser.add_argument("--outdir", default=str(RESULTS), help="folder for the output file")
    args = parser.parse_args()

    if args.provider == "anthropic":
        chat = AnthropicChat(args.model, max_dollars=args.max_dollars)
    elif args.provider == "openrouter":
        chat = OpenRouterChat(args.model, temperature=args.temperature, max_dollars=args.max_dollars)
    else:
        chat = OllamaChat(args.model, temperature=args.temperature, context_tokens=args.context)
    formats = ["totals", "log"] if args.history == "both" else [args.history]
    buyers = [llm_buyer(chat, f, args.warned, args.rules, args.recent) for f in formats] + [FollowTheLeader, MWUFast, SwapRegret, SwapRegretFast, BidYourValue]
    sellers = [make_seller(spec) for spec in args.sellers.split(",")]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out = outdir / f"llm_{chat.label}_{args.history}_T{args.rounds}_s{args.seeds}{tag}.json"

    # runs already saved by an earlier, interrupted call are kept and skipped
    runs = json.loads(out.read_text()) if out.exists() else []
    done = {(r["seller"], r["buyer"], r["seed"]) for r in runs}
    if done:
        print(f"Resuming: {len(done)} runs already in {out}")

    print(f"{'seller':<24}{'buyer':<34}{'revenue':>9}{'buyer util':>12}{'mean-based':>12}{'bad':>5}{'s/round':>9}")
    for seller in sellers:
        for buyer in buyers:
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                if (seller.name, buyer.name, seed) not in done:
                    runs.append(play(seller, buyer, args.rounds, seed))
                    out.write_text(json.dumps(runs))  # save after every run
            batch = [r for r in runs if r["seller"] == seller.name and r["buyer"] == buyer.name]
            bad = sum(r.get("bad_replies", 0) for r in batch)
            secs = np.mean([r.get("seconds_per_round", 0.0) for r in batch])
            print(f"{seller.name:<24}{buyer.name:<34}"
                  f"{np.mean([r['revenue_per_round'] for r in batch]):>9.3f}"
                  f"{np.mean([r['buyer_utility_per_round'] for r in batch]):>12.3f}"
                  f"{np.mean([r['mean_based_score'] for r in batch]):>12.2f}{bad:>5}{secs:>9.2f}")

    print(f"\nSaved {len(runs)} runs to {out}")
    if args.provider in ("anthropic", "openrouter"):
        print(f"API use this process: {chat.input_tokens} input and {chat.output_tokens} output tokens, "
              f"${chat.dollars():.3f}, {chat.refusals} refusals")
    if args.provider == "openrouter":
        print(f"Providers: {chat.providers}")


if __name__ == "__main__":
    main()
