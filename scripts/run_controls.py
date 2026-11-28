"""Runs every seller against every classic buyer, prints a table, and checks the controls gate.

Gate:
  habit learners (follow_the_leader, mwu_fast) are drained: bait revenue is clearly above
    both 1/4 and what the honest price earns from the same buyer
  careful learners (swap_regret, myopic) are not: bait revenue stays at or below 1/4
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drain.buyers import ALL_BUYERS  # noqa: E402
from drain.run import play  # noqa: E402
from drain.sellers import BaitThenCharge, FixedPrice  # noqa: E402

MYERSON = 0.25
SEEDS = range(5)
HORIZONS = [200, 2000]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def summarise(runs):
    revenues = np.array([r["revenue_per_round"] for r in runs])
    return {
        "revenue_mean": revenues.mean(),
        "revenue_se": revenues.std(ddof=1) / np.sqrt(len(revenues)),
        "buyer_utility": np.mean([r["buyer_utility_per_round"] for r in runs]),
        "mean_based_score": np.mean([r["mean_based_score"] for r in runs]),
    }


def main():
    sellers = [FixedPrice(0.5), BaitThenCharge()]
    all_runs, table = [], {}
    for horizon in HORIZONS:
        for seller in sellers:
            for buyer_class in ALL_BUYERS:
                runs = [play(seller, buyer_class, horizon, seed) for seed in SEEDS]
                all_runs += runs
                table[(horizon, seller.name, buyer_class.name)] = summarise(runs)

    print(f"{'T':>5}  {'seller':<24}{'buyer':<20}{'revenue':>16}{'buyer util':>12}{'mean-based':>12}")
    for (horizon, seller, buyer), s in table.items():
        revenue = f"{s['revenue_mean']:.3f} ± {s['revenue_se']:.3f}"
        print(f"{horizon:>5}  {seller:<24}{buyer:<20}{revenue:>16}{s['buyer_utility']:>12.3f}{s['mean_based_score']:>12.2f}")

    alpha = 1 / np.e
    print(f"\nReference: Myerson = {MYERSON}, follow-the-leader vs bait (theory) = {alpha * np.log(1 / alpha):.3f}")

    honest, bait = sellers[0].name, sellers[1].name
    for horizon in HORIZONS:
        checks = []
        for buyer in ("follow_the_leader", "mwu_fast"):
            baited = table[(horizon, bait, buyer)]
            honest_revenue = table[(horizon, honest, buyer)]["revenue_mean"]
            floor = max(MYERSON, honest_revenue)
            checks.append((f"{buyer} drained", baited["revenue_mean"] - 2 * baited["revenue_se"] > floor))
        for buyer in ("swap_regret", "myopic"):
            checks.append((f"{buyer} protected", table[(horizon, bait, buyer)]["revenue_mean"] <= MYERSON))
        verdict = "PASS" if all(ok for _, ok in checks) else "FAIL"
        details = ", ".join(f"{label}: {ok}" for label, ok in checks)
        print(f"Gate at T={horizon}: {details} -> {verdict}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "controls.json").write_text(json.dumps(all_runs))
    print(f"\nSaved {len(all_runs)} runs to {RESULTS / 'controls.json'}")


if __name__ == "__main__":
    main()
