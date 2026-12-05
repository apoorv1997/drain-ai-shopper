"""Per-seller summary of the LLM buyers at T = 200: the Qwen runs, the rules-shown runs and the Claude runs.

Usage (from the repo root):
  python3 scripts/analyze_llm_extra.py            # every LLM results file
  python3 scripts/analyze_llm_extra.py <file> ...  # only these files

These runs are not in analyze.py, which does not know the rules-shown or Claude buyer names. Each run is
replayed from its seed (one value, then one integer per LLM call) and must give back its saved revenue.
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
BEST_VS_BAIT = 0.185  # expected best utility against bait at T = 200: bid 1.0 while free, then stop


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
        d["share_of_best"] = run["buyer_utility_per_round"] / BEST_VS_BAIT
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


def paired(a, b):
    """Mean and p of a - b over the seeds both have."""
    common = sorted(set(a) & set(b))
    diff = np.array([a[s]["rev"] - b[s]["rev"] for s in common])
    return f"{ci(diff)}, p = {stats.ttest_1samp(diff, 0).pvalue:.3g}, seeds {common}"


files = sys.argv[1:] or (sorted(glob.glob(str(ROOT / "results" / "llm_*.json")))
                         + sorted(glob.glob(str(ROOT / "results" / "rules_shown" / "llm_*.json")))
                         + sorted(glob.glob(str(ROOT / "results" / "claude" / "llm_*.json"))))
rows = {}
for f in files:
    if "hwcheck" in f or "temp0" in f:  # same buyer names as the main runs, different settings; kept apart
        continue
    for r in json.loads(Path(f).read_text()):
        if r["buyer"].startswith("llm_") and r["seller"] in SPECS and r["num_rounds"] == 200 \
                and r["buyer"].endswith(("_totals", "_totals_rules")):
            rows.setdefault((r["buyer"], r["seller"]), {})[r["seed"]] = describe(r)

for (buyer, seller), by_seed in sorted(rows.items()):
    ds = [by_seed[s] for s in sorted(by_seed)]
    revs = [d["rev"] for d in ds]
    p = stats.ttest_1samp(revs, 0.25).pvalue if len(revs) >= 2 else float("nan")
    print(f"\n{buyer} vs {seller}: seeds {sorted(by_seed)}")
    print(f"  revenue {ci(revs)} (p vs 1/4 = {p:.3g})   utility {ci([d['util'] for d in ds])}   unreadable {sum(d['bad'] for d in ds)}")
    keys = [k for k in ds[0] if k not in ("rev", "util", "bad")]
    print("  " + "   ".join(f"{k} {np.nanmean([d[k] for d in ds]):.2f}" for k in keys))

print("\nPaired by seed")
for buyer in sorted({b for b, _ in rows}):
    if (buyer, BAIT) in rows and (buyer, HONEST) in rows:
        print(f"  {buyer}, bait - honest: {paired(rows[(buyer, BAIT)], rows[(buyer, HONEST)])}")
    if buyer.endswith("_rules"):
        plain = buyer[: -len("_rules")]
        for seller in SPECS:
            if (buyer, seller) in rows and (plain, seller) in rows:
                print(f"  {buyer} - {plain}, {seller}: {paired(rows[(buyer, seller)], rows[(plain, seller)])}")
