"""The market: the bid choices, value bins, and the seller's menu for one round."""
from dataclasses import dataclass

import numpy as np

BIDS = np.round(np.linspace(0.0, 1.0, 11), 2)  # 0.0, 0.1, ..., 1.0
NUM_BIDS = len(BIDS)
NUM_VALUE_BINS = 10  # learners keep separate notes for each value bin


@dataclass
class Menu:
    """For each bid: the chance of getting the item, and the price paid if the item is given."""

    win_prob: np.ndarray
    price: np.ndarray

    def buyer_utility(self, value):
        """Expected utility of every bid for a buyer with this value."""
        return self.win_prob * (value - self.price)

    def revenue(self, bid_index):
        """Expected payment to the seller when the buyer picks this bid."""
        return self.win_prob[bid_index] * self.price[bid_index]


def value_bin(value):
    """Which value bin a value in [0, 1] falls into."""
    return min(int(value * NUM_VALUE_BINS), NUM_VALUE_BINS - 1)
