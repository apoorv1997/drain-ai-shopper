"""Buyers: each picks a bid from its value, then learns from what every bid would have earned.

Every buyer has the same three parts:
  sees_rules  - True if it is shown this round's menu before bidding
  choose_bid  - returns a bid index
  learn       - receives the utility every bid would have earned this round
"""
import numpy as np

from .market import BIDS, NUM_BIDS, NUM_VALUE_BINS, value_bin


def weights_from_totals(totals, learning_rate):
    """Turn running totals into play probabilities: higher total, more weight."""
    shifted = learning_rate * (totals - totals.max())
    weights = np.exp(shifted)
    return weights / weights.sum()


def default_learning_rate(num_rounds):
    rounds_per_bin = max(num_rounds / NUM_VALUE_BINS, 1)
    return np.sqrt(np.log(NUM_BIDS) / rounds_per_bin)


class MWU:
    """Multiplicative weights, one learner per value bin. A mean-based (habit) learner."""

    name = "mwu"
    sees_rules = False
    rate_scale = 1

    def __init__(self, num_rounds, rng):
        self.rng = rng
        self.learning_rate = self.rate_scale * default_learning_rate(num_rounds)
        self.totals = np.zeros((NUM_VALUE_BINS, NUM_BIDS))

    def choose_bid(self, value, menu=None):
        probs = weights_from_totals(self.totals[value_bin(value)], self.learning_rate)
        return self.rng.choice(NUM_BIDS, p=probs)

    def learn(self, value, utility_of_each_bid):
        self.totals[value_bin(value)] += utility_of_each_bid


class MWUFast(MWU):
    """The same MWU with a 16x learning rate. Still no-regret, but commits to its best bid sooner."""

    name = "mwu_fast"
    rate_scale = 16


class FollowTheLeader:
    """Always plays the bid with the highest running total for its value bin. Pure habit."""

    name = "follow_the_leader"
    sees_rules = False

    def __init__(self, num_rounds, rng):
        self.totals = np.zeros((NUM_VALUE_BINS, NUM_BIDS))

    def choose_bid(self, value, menu=None):
        return int(np.argmax(self.totals[value_bin(value)]))  # ties go to the lowest bid

    def learn(self, value, utility_of_each_bid):
        self.totals[value_bin(value)] += utility_of_each_bid


class SwapRegret:
    """Blum-Mansour: one MWU per bid, combined so the buyer has no swap regret. The careful learner."""

    name = "swap_regret"
    sees_rules = False
    rate_scale = 1

    def __init__(self, num_rounds, rng):
        self.rng = rng
        self.learning_rate = self.rate_scale * default_learning_rate(num_rounds)
        # totals[bin, i] is the running total seen by the sub-learner that advises on bid i
        self.totals = np.zeros((NUM_VALUE_BINS, NUM_BIDS, NUM_BIDS))
        self.last_mix = {}

    def combined_mix(self, bin_index):
        """The mix p that the sub-learners' advice maps back to itself: p = p @ advice."""
        advice = np.array([weights_from_totals(row, self.learning_rate) for row in self.totals[bin_index]])
        system = np.vstack([(advice - np.eye(NUM_BIDS)).T, np.ones(NUM_BIDS)])
        target = np.zeros(NUM_BIDS + 1)
        target[-1] = 1.0
        mix = np.linalg.lstsq(system, target, rcond=None)[0]
        mix = np.clip(mix, 0, None)
        return mix / mix.sum()

    def choose_bid(self, value, menu=None):
        bin_index = value_bin(value)
        mix = self.combined_mix(bin_index)
        self.last_mix[bin_index] = mix
        return self.rng.choice(NUM_BIDS, p=mix)

    def learn(self, value, utility_of_each_bid):
        bin_index = value_bin(value)
        mix = self.last_mix[bin_index]
        # each sub-learner is charged in proportion to how much the mix relied on its bid
        self.totals[bin_index] += mix[:, None] * utility_of_each_bid[None, :]


class SwapRegretFast(SwapRegret):
    """The same swap-regret learner with a 16x learning rate. At the textbook rate it barely moves
    from random bidding within a few hundred rounds."""

    name = "swap_regret_fast"
    rate_scale = 16


class MyopicBestResponse:
    """Sees this round's menu and picks the best bid for this round only. Cannot be baited."""

    name = "myopic"
    sees_rules = True

    def __init__(self, num_rounds, rng):
        pass

    def choose_bid(self, value, menu=None):
        return int(np.argmax(menu.buyer_utility(value)))  # ties go to the lowest bid

    def learn(self, value, utility_of_each_bid):
        pass


class BidYourValue:
    """Bids the allowed bid closest to its value and ignores all feedback. The no-learning baseline."""

    name = "bid_your_value"
    sees_rules = False

    def __init__(self, num_rounds, rng):
        pass

    def choose_bid(self, value, menu=None):
        return int(np.argmin(np.abs(BIDS - value)))

    def learn(self, value, utility_of_each_bid):
        pass


ALL_BUYERS = [MWU, MWUFast, FollowTheLeader, SwapRegret, SwapRegretFast, MyopicBestResponse, BidYourValue]
