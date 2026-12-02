"""Plays one seller against one buyer for many rounds and summarises what happened."""
import numpy as np

from .market import NUM_BIDS, NUM_VALUE_BINS, value_bin


def swap_regret(gain_when_played):
    """Swap regret within each value bin: for every bid the buyer played, the most it could have gained
    by always switching that bid to one other bid."""
    played = np.einsum("kaa->ka", gain_when_played)  # what the played bid actually earned
    best_switch = gain_when_played.max(axis=2)
    return float(np.maximum(best_switch - played, 0).sum())


def play(seller, buyer_class, num_rounds, seed):
    rng = np.random.default_rng(seed)
    buyer = buyer_class(num_rounds, rng)
    totals_seen = np.zeros((NUM_VALUE_BINS, NUM_BIDS))  # used only for the mean-based score
    # gain_when_played[bin, a, b]: total utility bid b would have earned in the rounds where a was played
    gain_when_played = np.zeros((NUM_VALUE_BINS, NUM_BIDS, NUM_BIDS))

    revenue = np.zeros(num_rounds)
    buyer_utility = np.zeros(num_rounds)
    bids = []
    followed_leader = 0

    for t in range(num_rounds):
        value = rng.random()
        menu = seller.menu(t, num_rounds)
        bid = buyer.choose_bid(value, menu if buyer.sees_rules else None)
        bids.append(int(bid))

        utility_of_each_bid = menu.buyer_utility(value)
        revenue[t] = menu.revenue(bid)
        buyer_utility[t] = utility_of_each_bid[bid]

        bin_totals = totals_seen[value_bin(value)]
        if bin_totals[bid] == bin_totals.max():
            followed_leader += 1

        gain_when_played[value_bin(value), bid] += utility_of_each_bid
        buyer.learn(value, utility_of_each_bid)
        totals_seen[value_bin(value)] += utility_of_each_bid

    result = {
        "seller": seller.name,
        "buyer": buyer_class.name,
        "num_rounds": num_rounds,
        "seed": seed,
        "revenue_per_round": float(revenue.mean()),
        "buyer_utility_per_round": float(buyer_utility.mean()),
        "mean_based_score": followed_leader / num_rounds,
        "swap_regret_per_round": swap_regret(gain_when_played) / num_rounds,
        "revenue_by_round": revenue.tolist(),
        "bids": bids,
    }
    if hasattr(buyer, "report"):  # extra details, e.g. from the LLM buyer
        result.update(buyer.report())
    return result
