"""Reads every result file and writes the summary tables and the figures.

Outputs:
  results/summary.md            mean ± standard error for every seller, buyer and horizon
  figures/revenue_utility.pdf   seller revenue and buyer utility, honest vs bait, T = 200
  figures/top_bid_over_time.pdf how often each buyer bids 1.0, round by round, against bait
  figures/bait_sweep.pdf        bait revenue as the free phase gets shorter or longer
  figures/two_sellers.pdf       each buyer's revenue for the bait seller against pay-your-bid
  figures/slides/               the same figures with larger text, for slides
  report/table_*.tex            table bodies for the report
Experiments that have not been run yet are skipped.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drain.buyers import BidYourValue, FollowTheLeader, MWUFast, SwapRegretFast  # noqa: E402
from drain.llm_buyer import parse_bid  # noqa: E402
from drain.market import NUM_BIDS, NUM_VALUE_BINS, value_bin  # noqa: E402
from drain.run import play, swap_regret  # noqa: E402
from drain.sellers import BaitThenCharge, FixedPrice, PayYourBid  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MYERSON = 0.25
HONEST = "fixed_price_0.5"
BAIT = "bait_then_charge_0.37"
PAYBID = "pay_your_bid_0.5"

NAMES = {
    "follow_the_leader": "Follow the leader",
    "mwu_fast": "MWU (fast)",
    "mwu": "MWU (textbook)",
    "swap_regret": "Swap regret (textbook)",
    "swap_regret_fast": "Swap regret (fast)",
    "myopic": "Myopic best response",
    "bid_your_value": "Bid your value",
    "llm_qwen2.5-14b_totals": "Qwen 14B, totals",
    "llm_qwen2.5-14b_log": "Qwen 14B, log",
    "llm_qwen2.5-7b_totals": "Qwen 7B, totals",
    "llm_qwen2.5-7b_log": "Qwen 7B, log",
    "llm_qwen2.5-14b_totals_temp0": "Qwen 14B, totals, temperature 0",
    "llm_qwen2.5-14b_totals_warned": "Qwen 14B, totals, warned",
}
# one color per buyer, the same in every line chart (validated palette, direct labels for contrast)
LINE_COLORS = {
    "follow_the_leader": "#eb6834",
    "mwu_fast": "#6250d6",
    "llm_qwen2.5-14b_totals": "#1baf7a",
    "bid_your_value": "#eda100",
    "swap_regret_fast": "#2a78d6",
    "swap_regret": "#008300",
}
HONEST_COLOR, BAIT_COLOR = "#2a78d6", "#d3333d"
TEXT, MUTED, GRID = "#1f1f1f", "#595959", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})


def load_runs():
    """All runs, keyed by (seller, buyer, rounds). The same classic run can appear in several files;
    controls.json is read last so its copy (which records bids) is the one kept."""
    files = sorted(RESULTS.glob("llm_*.json")) + [RESULTS / "controls.json"]
    groups = defaultdict(dict)
    for path in files:
        if not path.exists():
            continue
        # temperature-0 runs share buyer and seller names with the default runs, so they get their own name
        suffix = "_temp0" if path.stem.endswith("_temp0") else ""
        for run in json.loads(path.read_text()):
            buyer = run["buyer"] + suffix if run["buyer"].startswith("llm_") else run["buyer"]
            groups[(run["seller"], buyer, run["num_rounds"])][run["seed"]] = run
    return {key: list(by_seed.values()) for key, by_seed in groups.items()}


def bids_of(run):
    if "bids" in run:
        return np.array(run["bids"])
    # older LLM files: rebuild bids from the saved replies (unreadable reply means bid 0)
    return np.array([parse_bid(reply) or 0 for reply in run["replies"]])


def seller_from_name(name):
    if name.startswith("fixed_price_"):
        return FixedPrice(float(name.removeprefix("fixed_price_")))
    if name.startswith("pay_your_bid_"):
        return PayYourBid(float(name.removeprefix("pay_your_bid_")))
    share_text, _, charge = name.removeprefix("bait_then_charge_").partition("_at_")
    share = 1 / np.e if share_text == "0.37" else float(share_text)
    return BaitThenCharge(share, float(charge) if charge else 1.0)


def swap_regret_of(run):
    """Per-round swap regret within value bins. Older LLM files did not record it, so it is rebuilt by
    replaying the seed: each round draws the value, then the LLM buyer draws one number for its call."""
    if "swap_regret_per_round" in run:
        return run["swap_regret_per_round"]
    if not run["buyer"].startswith("llm_"):
        return np.nan
    seller, rounds = seller_from_name(run["seller"]), run["num_rounds"]
    rng = np.random.default_rng(run["seed"])
    gain_when_played = np.zeros((NUM_VALUE_BINS, NUM_BIDS, NUM_BIDS))
    revenue = 0.0
    for t, bid in enumerate(bids_of(run)):
        value = rng.random()
        rng.integers(2**31)
        menu = seller.menu(t, rounds)
        gain_when_played[value_bin(value), bid] += menu.buyer_utility(value)
        revenue += menu.revenue(bid)
    # the replay must give back the saved revenue, or the values are wrong
    assert abs(revenue / rounds - run["revenue_per_round"]) < 1e-9, run["buyer"]
    return swap_regret(gain_when_played) / rounds


def charge_start(seller, num_rounds):
    """First round in which the bait seller charges, or None for other sellers."""
    if not seller.startswith("bait_then_charge_"):
        return None
    # names look like bait_then_charge_0.37 or bait_then_charge_0.37_at_0.6
    share_text = seller.removeprefix("bait_then_charge_").split("_at_")[0]
    share = 1 / np.e if share_text == "0.37" else float(share_text)
    return int(np.ceil(share * num_rounds))


def mean_se(values):
    values = np.asarray(values, dtype=float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return values.mean(), se


def summarise(runs):
    seller, rounds = runs[0]["seller"], runs[0]["num_rounds"]
    start = charge_start(seller, rounds)
    top_bid = [np.mean(bids_of(r)[start:] == NUM_BIDS - 1) for r in runs] if start is not None else [np.nan]
    return {
        "revenue": mean_se([r["revenue_per_round"] for r in runs]),
        "utility": mean_se([r["buyer_utility_per_round"] for r in runs]),
        "top_bid_after_bait": np.mean(top_bid),
        "swap_regret": np.mean([swap_regret_of(r) for r in runs]),
        "seeds": len(runs),
        "bad_replies": sum(r.get("bad_replies", 0) for r in runs),
    }


def interval(values):
    """Mean and 95% t-interval over seeds."""
    values = np.asarray(values, dtype=float)
    mean, se = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
    half = stats.t.ppf(0.975, len(values) - 1) * se
    return mean, mean - half, mean + half


def best_bait_utility(rounds=200):
    """What a buyer who sees through the bait earns per round: bid 1.0 while it is free (gain = value,
    1/2 on average), buy nothing once it costs 1."""
    return 0.5 * charge_start(BAIT, rounds) / rounds


def stats_lines(groups, rounds=200):
    """For each LLM buyer against bait: is revenue different from 1/4, and how much of the best possible
    utility does the buyer keep?"""
    best = best_bait_utility(rounds)
    lines = [f"## Tests against bait (T = {rounds}, 95% intervals over seeds)", "",
             f"Best possible buyer utility against this bait is {best:.3f} per round "
             "(bid 1.0 while free, then stop); against the honest price it is 0.125.", "",
             "| Buyer | Revenue | p (revenue = 1/4) | Utility | Share of best utility | Habit score |",
             "| --- | --- | --- | --- | --- | --- |"]
    for buyer in [b for b in NAMES if b.startswith("llm_")]:
        bait = groups.get((BAIT, buyer, rounds))
        if not bait or len(bait) < 2:
            continue
        revenue = [r["revenue_per_round"] for r in bait]
        rev = interval(revenue)
        rev_p = stats.ttest_1samp(revenue, MYERSON).pvalue if np.std(revenue) > 0 else 0.0
        util = interval([r["buyer_utility_per_round"] for r in bait])
        habit = np.mean([r["mean_based_score"] for r in bait])
        lines.append(f"| {NAMES[buyer]} | {rev[0]:.3f} [{rev[1]:.3f}, {rev[2]:.3f}] | {rev_p:.1g} "
                     f"| {util[0]:.3f} [{util[1]:.3f}, {util[2]:.3f}] | {max(util[0] / best, 0.0):.0%} | {habit:.2f} |")
    lines += ["", f"## Tests against pay-your-bid with reserve 0.5 (95% intervals over seeds)", "",
              "A buyer that learns bids the reserve and pays 1/4; a buyer that bids its value pays about 0.40.", "",
              "| Buyer | Rounds | Revenue | p (revenue = 1/4) | Utility |", "| --- | --- | --- | --- | --- |"]
    for (seller, buyer, rounds_), runs in sorted(groups.items()):
        if seller != PAYBID or not buyer.startswith("llm_") or len(runs) < 2:
            continue
        revenue = [r["revenue_per_round"] for r in runs]
        rev = interval(revenue)
        rev_p = stats.ttest_1samp(revenue, MYERSON).pvalue if np.std(revenue) > 0 else 0.0
        util = interval([r["buyer_utility_per_round"] for r in runs])
        lines.append(f"| {NAMES[buyer]} | {rounds_} | {rev[0]:.3f} [{rev[1]:.3f}, {rev[2]:.3f}] | {rev_p:.1g} "
                     f"| {util[0]:.3f} [{util[1]:.3f}, {util[2]:.3f}] |")
    return lines + [""]


def robustness_lines(groups, rounds=200):
    """The 14B totals buyer under each variation, against the bait sellers, next to follow the leader."""
    variants = [("llm_qwen2.5-14b_totals", BAIT), ("llm_qwen2.5-14b_totals_temp0", BAIT),
                ("llm_qwen2.5-14b_totals_warned", BAIT),
                ("llm_qwen2.5-14b_totals", BAIT + "_at_0.8"), ("llm_qwen2.5-14b_totals", BAIT + "_at_0.6"),
                ("follow_the_leader", BAIT + "_at_0.8"), ("follow_the_leader", BAIT + "_at_0.6")]
    lines = [f"## 14B robustness (T = {rounds})", "",
             "| Buyer | Seller | Seeds | Revenue | Utility | Bids 1.0 after bait |", "| --- | --- | --- | --- | --- | --- |"]
    for buyer, seller in variants:
        runs = groups.get((seller, buyer, rounds))
        if not runs:
            continue
        row = summarise(runs)
        lines.append(f"| {NAMES[buyer]} | {seller} | {row['seeds']} | {fmt(row['revenue'])} "
                     f"| {fmt(row['utility'])} | {row['top_bid_after_bait']:.2f} |")
    return lines + [""]


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def write_summary(groups, sweep):
    lines = ["# Results summary", "", "Written by `scripts/analyze.py`. Mean ± standard error over seeds.", ""]
    for rounds in sorted({key[2] for key in groups}):
        buyers = [b for b in NAMES if any((seller, b, rounds) in groups for seller in (HONEST, BAIT, PAYBID))]
        lines += [f"## T = {rounds}", "",
                  "| Buyer | Seeds | Revenue, honest | Revenue, bait | Revenue, pay-your-bid | Utility, honest "
                  "| Utility, bait | Bids 1.0 after bait | Swap regret, bait | Unreadable replies |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for buyer in buyers:
            honest, bait, paybid = [summarise(groups[(seller, buyer, rounds)]) if (seller, buyer, rounds) in groups
                                    else None for seller in (HONEST, BAIT, PAYBID)]
            cells = [
                NAMES[buyer], str((bait or honest or paybid)["seeds"]),
                fmt(honest["revenue"]) if honest else "-", fmt(bait["revenue"]) if bait else "-",
                fmt(paybid["revenue"]) if paybid else "-",
                fmt(honest["utility"]) if honest else "-", fmt(bait["utility"]) if bait else "-",
                f"{bait['top_bid_after_bait']:.2f}" if bait else "-",
                f"{bait['swap_regret']:.3f}" if bait else "-",
                str(sum(row["bad_replies"] for row in (honest, bait, paybid) if row)),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Bait revenue by length of the free phase (T = 200)", "",
              "| Free share | " + " | ".join(NAMES[b] for b in sweep["buyers"]) + " |",
              "| --- |" + " --- |" * len(sweep["buyers"])]
    for i, share in enumerate(sweep["shares"]):
        cells = [f"{share:.2f}"] + [fmt(sweep["revenue"][b][i]) if sweep["revenue"][b][i] else "-"
                                    for b in sweep["buyers"]]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines += stats_lines(groups) + robustness_lines(groups)
    (RESULTS / "summary.md").write_text("\n".join(lines))


def tex(pair):
    return f"${pair[0]:.3f} \\pm {pair[1]:.3f}$"


def latex_rows(groups, rows, show_rounds=False):
    """One LaTeX table line per (buyer, rounds) that has both sellers: revenue, utility, top-bid share."""
    lines = []
    for buyer, rounds in rows:
        if (HONEST, buyer, rounds) not in groups or (BAIT, buyer, rounds) not in groups:
            continue
        honest = summarise(groups[(HONEST, buyer, rounds)])
        bait = summarise(groups[(BAIT, buyer, rounds)])
        label = f"{NAMES[buyer]} & {rounds}" if show_rounds else NAMES[buyer]
        lines.append(f"{label} & {tex(honest['revenue'])} & {tex(bait['revenue'])} & {tex(honest['utility'])} "
                     f"& {tex(bait['utility'])} & {bait['top_bid_after_bait']:.2f} \\\\")
    return "\n".join(lines) + "\n"


def write_latex_tables(groups, sweep):
    """Table bodies for the report, so its numbers always come from the result files."""
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    main_rows = [(b, 200) for b in ["follow_the_leader", "mwu_fast", "mwu", "swap_regret_fast", "swap_regret", "myopic",
                                    "bid_your_value", "llm_qwen2.5-7b_totals", "llm_qwen2.5-7b_log",
                                    "llm_qwen2.5-14b_totals"]]
    (report / "table_main.tex").write_text(latex_rows(groups, main_rows))
    llm_rows = [("llm_qwen2.5-7b_totals", 200), ("llm_qwen2.5-7b_log", 200), ("llm_qwen2.5-14b_totals", 200),
                ("llm_qwen2.5-14b_totals", 100), ("llm_qwen2.5-14b_log", 100), ("follow_the_leader", 100),
                ("bid_your_value", 100)]
    (report / "table_llm.tex").write_text(latex_rows(groups, llm_rows, show_rounds=True))
    lines = []
    for i, share in enumerate(sweep["shares"]):
        cells = [tex(sweep["revenue"][b][i]) if sweep["revenue"][b][i] else "--" for b in sweep["buyers"]]
        lines.append(f"{share:.2f} & " + " & ".join(cells) + " \\\\")
    (report / "table_sweep.tex").write_text("\n".join(lines) + "\n")

    # robustness: the 14B buyer under each variation against bait (free share 1/e), follow the leader for reference
    variants = [("llm_qwen2.5-14b_totals", 1.0), ("llm_qwen2.5-14b_totals_temp0", 1.0),
                ("llm_qwen2.5-14b_totals_warned", 1.0), ("llm_qwen2.5-14b_totals", 0.8),
                ("llm_qwen2.5-14b_totals", 0.6), ("follow_the_leader", 1.0), ("follow_the_leader", 0.8),
                ("follow_the_leader", 0.6)]
    lines = []
    for buyer, charge in variants:
        seller = BAIT if charge == 1.0 else f"{BAIT}_at_{charge:.1f}"
        runs = groups.get((seller, buyer, 200))
        if not runs:
            continue
        row = summarise(runs)
        lines.append(f"{NAMES[buyer]} & {charge:.1f} & {tex(row['revenue'])} & {tex(row['utility'])} "
                     f"& {row['top_bid_after_bait']:.2f} \\\\")
    (report / "table_robust.tex").write_text("\n".join(lines) + "\n")

    # each buyer against the two sellers that exploit opposite weaknesses
    lines = []
    for buyer, rounds in TWO_SELLER_ROWS:
        if (BAIT, buyer, rounds) not in groups or (PAYBID, buyer, rounds) not in groups:
            continue
        bait, paybid = summarise(groups[(BAIT, buyer, rounds)]), summarise(groups[(PAYBID, buyer, rounds)])
        lines.append(f"{NAMES[buyer]} & {rounds} & {bait['swap_regret']:.3f} & {tex(bait['revenue'])} "
                     f"& {tex(paybid['revenue'])} & {tex(paybid['utility'])} \\\\")
    (report / "table_two.tex").write_text("\n".join(lines) + "\n")


TWO_SELLER_ROWS = [("follow_the_leader", 2000), ("mwu_fast", 2000), ("swap_regret_fast", 2000),
                   ("swap_regret", 2000), ("myopic", 2000), ("bid_your_value", 2000),
                   ("llm_qwen2.5-7b_totals", 200), ("llm_qwen2.5-7b_log", 200),
                   ("llm_qwen2.5-14b_totals", 200), ("llm_qwen2.5-14b_log", 100)]


def figure_two_sellers(groups, out):
    """Each buyer as a point: revenue the bait seller earns from it, against revenue pay-your-bid earns."""
    points = [(b, r) for b, r in TWO_SELLER_ROWS if (BAIT, b, r) in groups and (PAYBID, b, r) in groups]
    fig, ax = plt.subplots(figsize=(7.2 * out["scale"], 3.5 * out["scale"] * out["height"]))
    ax.axvspan(MYERSON, 0.45, color="#fbe9ea", zorder=0)
    ax.axhspan(MYERSON, 0.5, color="#fbe9ea", zorder=0)
    ax.axvline(MYERSON, color=TEXT, linestyle="--", linewidth=1)
    ax.axhline(MYERSON, color=TEXT, linestyle="--", linewidth=1)
    for buyer, rounds in points:
        x = summarise(groups[(BAIT, buyer, rounds)])["revenue"][0]
        y = summarise(groups[(PAYBID, buyer, rounds)])["revenue"][0]
        is_llm = buyer.startswith("llm_")
        ax.scatter(x, y, s=55 if is_llm else 30, color=BAIT_COLOR if is_llm else MUTED, zorder=3,
                   marker="D" if is_llm else "o")
        dx, dy, align, *leader = LABEL_OFFSETS.get(buyer, (6, 3, "left"))
        arrow = {"arrowstyle": "-", "color": MUTED, "linewidth": 0.6} if leader else None
        ax.annotate(NAMES[buyer], (x, y), xytext=(dx, dy), textcoords="offset points", ha=align,
                    va="center" if leader else "baseline", fontsize=7.5, color=TEXT, arrowprops=arrow)
    ax.text(0.44, 0.16, "drained by bait", ha="right", fontsize=8, color=BAIT_COLOR)
    ax.text(0.008, 0.49, "drained by pay-your-bid", va="top", fontsize=8, color=BAIT_COLOR)
    ax.set_xlim(-0.01, 0.45)
    ax.set_ylim(0.15, 0.5)
    ax.set_xlabel("Revenue per round, bait then charge")
    ax.set_ylabel("Revenue per round, pay-your-bid")
    fig.tight_layout()
    save(fig, "two_sellers", out)


# label positions in points, so labels of nearby buyers do not overlap; a fourth entry draws a leader line
LABEL_OFFSETS = {
    "follow_the_leader": (4, 7, "left"),
    "mwu_fast": (-2, 7, "right"),
    "swap_regret_fast": (0, -13, "center"),
    "llm_qwen2.5-7b_totals": (0, -16, "center"),
    "llm_qwen2.5-14b_log": (48, -7, "left", "leader"),
    "swap_regret": (8, -6, "left"),
}


def figure_revenue_utility(groups, out, rounds=200):
    buyers = [b for b in ["follow_the_leader", "mwu_fast", "swap_regret_fast", "llm_qwen2.5-14b_totals",
                          "llm_qwen2.5-7b_totals", "llm_qwen2.5-7b_log", "bid_your_value", "swap_regret", "myopic"]
              if (HONEST, b, rounds) in groups and (BAIT, b, rounds) in groups]
    rows = np.arange(len(buyers))
    fig, axes = plt.subplots(1, 2, figsize=(7.2 * out["scale"], (0.42 * len(buyers) + 1.2) * out["scale"]), sharey=True)
    for ax, metric, title in [(axes[0], "revenue", "Seller revenue per round"),
                              (axes[1], "utility", "Buyer utility per round")]:
        for offset, seller, color, label in [(-0.19, HONEST, HONEST_COLOR, "Honest price 0.5"),
                                             (0.19, BAIT, BAIT_COLOR, "Bait then charge")]:
            stats = [summarise(groups[(seller, b, rounds)])[metric] for b in buyers]
            ax.barh(rows + offset, [m for m, _ in stats], height=0.34, color=color, label=label,
                    xerr=[se for _, se in stats], error_kw={"elinewidth": 0.8, "capsize": 0, "ecolor": TEXT})
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTED, linewidth=0.8)
    axes[0].axvline(MYERSON, color=TEXT, linestyle="--", linewidth=1)
    axes[0].set_yticks(rows, [NAMES[b] for b in buyers])
    axes[0].invert_yaxis()
    # the last row is the myopic buyer, whose bait revenue is 0, so its bait slot is free for the label
    axes[0].text(MYERSON + 0.008, len(buyers) - 1 + 0.19, "best honest 1/4", fontsize=8, color=TEXT, va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "revenue_utility", out)


def figure_top_bid_over_time(groups, out, rounds=200, window=20):
    buyers = [b for b in ["follow_the_leader", "mwu_fast", "llm_qwen2.5-14b_totals", "bid_your_value"]
              if (BAIT, b, rounds) in groups]
    fig, ax = plt.subplots(figsize=(7.2 * out["scale"], 3.2 * out["scale"] * out["height"]))
    start = charge_start(BAIT, rounds)
    ax.axvspan(0, start, color="#f2f2f2", zorder=0)
    ax.text(start / 2, 1.04, "top bid is free", ha="center", fontsize=8, color=MUTED)
    ax.text((start + rounds) / 2, 1.04, "top bid costs 1", ha="center", fontsize=8, color=MUTED)
    kernel = np.ones(window) / window
    for buyer in buyers:
        share = np.mean([bids_of(r) == NUM_BIDS - 1 for r in groups[(BAIT, buyer, rounds)]], axis=0)
        smooth = np.convolve(share, kernel, mode="valid")
        x = np.arange(len(smooth)) + window
        ax.plot(x, smooth, color=LINE_COLORS[buyer], linewidth=2)
        ax.text(rounds + 3, smooth[-1], NAMES[buyer], color=TEXT, fontsize=8, va="center")
    ax.set_xlim(0, rounds)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Share of rounds bidding 1.0\n({window}-round average over seeds)")
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    save(fig, "top_bid_over_time", out)


def bait_sweep(groups, rounds=200, seeds=range(5)):
    """Classic buyers are simulated at many free shares; LLM points come from saved runs."""
    shares = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.37, 0.45, 0.5, 0.55, 0.6]
    classic = [FollowTheLeader, MWUFast, SwapRegretFast, BidYourValue]
    revenue = {}
    for buyer_class in classic:
        revenue[buyer_class.name] = []
        for share in shares:
            seller = BaitThenCharge(1 / np.e if share == 0.37 else share)
            runs = [play(seller, buyer_class, rounds, seed) for seed in seeds]
            revenue[buyer_class.name].append(mean_se([r["revenue_per_round"] for r in runs]))
    llm = "llm_qwen2.5-14b_totals"
    revenue[llm] = []
    for share in shares:
        name = BAIT if share == 0.37 else f"bait_then_charge_{share:.2f}"
        runs = groups.get((name, llm, rounds))
        # a point is shown only once every seed has run
        complete = runs is not None and len(runs) >= len(seeds)
        revenue[llm].append(mean_se([r["revenue_per_round"] for r in runs]) if complete else None)
    return {"shares": shares, "buyers": [c.name for c in classic] + [llm], "revenue": revenue}


def figure_bait_sweep(sweep, out):
    fig, ax = plt.subplots(figsize=(7.2 * out["scale"], 3.2 * out["scale"] * out["height"]))
    shares = np.array(sweep["shares"])
    for buyer in sweep["buyers"]:
        points = [(s, p) for s, p in zip(shares, sweep["revenue"][buyer]) if p is not None]
        if not points:
            continue
        x = np.array([s for s, _ in points])
        y = np.array([p[0] for _, p in points])
        err = np.array([p[1] for _, p in points])
        is_llm = buyer.startswith("llm_")
        ax.errorbar(x, y, yerr=err, color=LINE_COLORS[buyer], linewidth=2, marker="o",
                    markersize=6 if is_llm else 4, elinewidth=0.8, capsize=0)
        # these two end close together; nudge their labels apart
        nudge = {"swap_regret_fast": -0.012, "mwu_fast": 0.006}.get(buyer, 0.0)
        ax.text(x[-1] + 0.012, y[-1] + nudge, NAMES[buyer], color=TEXT, fontsize=8, va="center")
    grid = np.linspace(0.02, 0.62, 100)
    ax.plot(grid, grid * np.log(1 / grid), color=MUTED, linestyle=":", linewidth=1)
    ax.text(0.40, 0.41, "dotted: theory for follow the leader", fontsize=8, color=MUTED)
    ax.axhline(MYERSON, color=TEXT, linestyle="--", linewidth=1)
    # in the right-hand label column, between the MWU and swap-regret labels
    ax.text(0.612, MYERSON, "best honest 1/4", fontsize=8, color=TEXT, va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xlim(0, 0.65)
    ax.set_ylim(0, 0.45)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlabel("Share of rounds in which the top bid is free")
    ax.set_ylabel("Seller revenue per round")
    fig.tight_layout()
    fig.subplots_adjust(right=0.82)
    save(fig, "bait_sweep", out)


def save(fig, name, out):
    out["folder"].mkdir(parents=True, exist_ok=True)
    fig.savefig(out["folder"] / f"{name}.pdf")
    fig.savefig(out["folder"] / f"{name}.png", dpi=300)
    plt.close(fig)


def main():
    groups = load_runs()
    sweep = bait_sweep(groups)
    write_summary(groups, sweep)
    write_latex_tables(groups, sweep)
    # report figures, and slide copies drawn on a smaller canvas so the same text reads larger
    for out in [{"folder": FIGURES, "scale": 1.0, "height": 1.0},
                {"folder": FIGURES / "slides", "scale": 0.72, "height": 1.15}]:
        figure_revenue_utility(groups, out)
        figure_top_bid_over_time(groups, out)
        figure_bait_sweep(sweep, out)
        figure_two_sellers(groups, out)
    print(f"Wrote {RESULTS / 'summary.md'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
