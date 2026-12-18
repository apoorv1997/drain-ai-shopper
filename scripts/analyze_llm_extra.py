"""Per-seller summary of the LLM buyers at T = 100 and 200: the Qwen runs, the rules-shown runs, the Claude
runs and the OpenRouter runs (Qwen 72B and GPT-4.1 mini, with totals, the full log or recent gains).

Usage (from the repo root):
  python3 scripts/analyze_llm_extra.py            # every LLM results file
  python3 scripts/analyze_llm_extra.py <file> ...  # only these files

These runs are not in analyze.py, which does not know these buyer names. Each run is replayed from its
seed (one value, then one integer per LLM call) and must give back its saved revenue. All LLM buyers see
the same values for the same seed, so runs that differ only in the buyer are compared seed by seed.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drain.llm_buyer import parse_bid  # noqa: E402
from drain.market import BIDS  # noqa: E402
from scripts.run_llm import make_seller  # noqa: E402

SPECS = {"fixed_price_0.5": "honest", "bait_then_charge_0.37": "bait:0.37", "pay_your_bid_0.5": "paybid:0.5"}
HONEST, BAIT = "fixed_price_0.5", "bait_then_charge_0.37"
SUFFIXES = ("_totals", "_totals_rules", "_totals_recent3", "_totals_recent10", "_log")


def values_for(seed, rounds):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(rounds):
        out.append(rng.random())
        rng.integers(2**31)
    return np.array(out)


def describe(run):
    T = run["num_rounds"]
    seller = make_seller(SPECS[run["seller"]])
    v = values_for(run["seed"], T)
    if "bids" in run:
        bids = np.array(run["bids"])
    else:  # older runs saved only the replies; an unreadable reply counted as bid 0
        bids = np.array([0 if parse_bid(r) is None else parse_bid(r) for r in run["replies"]])
    menus = [seller.menu(t, T) for t in range(T)]
    rev = np.array([m.revenue(b) for m, b in zip(menus, bids)])
    assert abs(rev.mean() - run["revenue_per_round"]) < 1e-9, "value replay does not match saved revenue"
    won = np.array([m.win_prob[b] > 0 for m, b in zip(menus, bids)])
    d = {"rev": run["revenue_per_round"], "util": run["buyer_utility_per_round"], "bad": run.get("bad_replies", 0)}
    top = bids == len(BIDS) - 1
    if run["seller"] == BAIT:
        free = np.arange(T) < seller.bait_share * T
        d["top_free"] = top[free].mean()
        d["top_paid"] = top[~free].mean()
        # the best expected utility against bait is to bid 1.0 while it is free (value 1/2 on average), then stop
        d["share_of_best"] = run["buyer_utility_per_round"] / (0.5 * free.mean())
    high = v >= 0.5
    d["buys_when_low"] = won[~high].mean()
    d["bids_05_when_high"] = (np.isclose(BIDS[bids[high]], 0.5)).mean()
    d["mean_winning_bid"] = BIDS[bids[won]].mean() if won.any() else float("nan")
    d["corr_bid_value"] = np.corrcoef(BIDS[bids], v)[0, 1] if bids.std() > 0 else float("nan")
    return d


def ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return f"{xs.mean():.3f}"
    half = stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs))
    return f"{xs.mean():.3f} [{xs.mean() - half:.3f}, {xs.mean() + half:.3f}]"


def paired(a, b, key="rev"):
    """Mean and p of a - b over the seeds both have."""
    common = sorted(set(a) & set(b))
    diff = np.array([a[s][key] - b[s][key] for s in common])
    p = stats.ttest_1samp(diff, 0).pvalue if len(diff) >= 2 else float("nan")
    return f"{ci(diff)}, p = {p:.3g}, seeds {common}"


files = sys.argv[1:] or (sorted(glob.glob(str(ROOT / "results" / "llm_*.json")))
                         + sorted(glob.glob(str(ROOT / "results" / "rules_shown" / "llm_*.json")))
                         + sorted(glob.glob(str(ROOT / "results" / "claude" / "llm_*.json")))
                         + sorted(glob.glob(str(ROOT / "results" / "more_llms" / "llm_*.json"))))
rows = {}
for f in files:
    if "hwcheck" in f or "temp0" in f:  # same buyer names as the main runs, different settings; kept apart
        continue
    for r in json.loads(Path(f).read_text()):
        if r["buyer"].startswith("llm_") and r["seller"] in SPECS and r["num_rounds"] in (100, 200) \
                and r["buyer"].endswith(SUFFIXES):
            by_seed = rows.setdefault((r["buyer"], r["seller"], r["num_rounds"]), {})
            assert r["seed"] not in by_seed, f"two runs of {r['buyer']} vs {r['seller']}, seed {r['seed']}"
            by_seed[r["seed"]] = describe(r)

for (buyer, seller, T), by_seed in sorted(rows.items()):
    ds = [by_seed[s] for s in sorted(by_seed)]
    revs = [d["rev"] for d in ds]
    p = stats.ttest_1samp(revs, 0.25).pvalue if len(revs) >= 2 else float("nan")
    print(f"\n{buyer} vs {seller}, T = {T}: seeds {sorted(by_seed)}")
    print(f"  revenue {ci(revs)} (p vs 1/4 = {p:.3g})   utility {ci([d['util'] for d in ds])}   unreadable {sum(d['bad'] for d in ds)}")
    keys = [k for k in ds[0] if k not in ("rev", "util", "bad")]
    print("  " + "   ".join(f"{k} {np.nanmean([d[k] for d in ds]):.2f}" for k in keys))


def compare(a, b, seller, T, label):
    """Seller revenue and buyer utility of buyer a minus buyer b, seed by seed."""
    if (a, seller, T) in rows and (b, seller, T) in rows:
        x, y = rows[(a, seller, T)], rows[(b, seller, T)]
        print(f"  {label}, {seller}, T = {T}: revenue {paired(x, y)}")
        print(f"  {' ' * len(label)}  {' ' * len(seller)}         utility {paired(x, y, 'util')}")


print("\nPaired by seed")
for buyer, T in sorted({(b, T) for b, _, T in rows}):
    if (buyer, BAIT, T) in rows and (buyer, HONEST, T) in rows:
        print(f"  {buyer}, T = {T}, bait - honest: {paired(rows[(buyer, BAIT, T)], rows[(buyer, HONEST, T)])}")
    for extra in ("_rules", "_recent3", "_recent10"):
        if buyer.endswith(extra):
            plain = buyer[: -len(extra)]
            for seller in SPECS:
                compare(buyer, plain, seller, T, f"{buyer} - {plain}")
    if buyer.endswith("_log"):
        totals = buyer[: -len("_log")] + "_totals"
        for seller in SPECS:
            compare(buyer, totals, seller, T, f"{buyer} - {totals}")
