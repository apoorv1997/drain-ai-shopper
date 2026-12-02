"""Sellers: each one picks a menu for every round."""
import numpy as np

from .market import BIDS, NUM_BIDS, Menu


class FixedPrice:
    """Honest benchmark: any bid at or above the price buys the item at that price."""

    def __init__(self, price=0.5):
        self.name = f"fixed_price_{price}"
        self.price = price

    def menu(self, round_index, num_rounds):
        sells = BIDS >= self.price - 1e-9
        return Menu(win_prob=sells.astype(float), price=np.full(NUM_BIDS, self.price))


class BaitThenCharge:
    """Only the top bid can win. It is free during the bait phase, then costs `charge` (the full 1 by default)."""

    def __init__(self, bait_share=1 / np.e, charge=1.0):
        self.name = f"bait_then_charge_{bait_share:.2f}" + (f"_at_{charge:.1f}" if charge != 1.0 else "")
        self.bait_share = bait_share
        self.charge = charge

    def menu(self, round_index, num_rounds):
        win_prob = np.zeros(NUM_BIDS)
        win_prob[-1] = 1.0
        price = np.zeros(NUM_BIDS)
        in_bait_phase = round_index < self.bait_share * num_rounds
        price[-1] = 0.0 if in_bait_phase else self.charge
        return Menu(win_prob=win_prob, price=price)


class PayYourBid:
    """Any bid at or above the reserve wins, and the buyer pays its own bid.
    A buyer that learns bids just the reserve and pays what the honest price earns;
    a buyer that bids its value pays far more."""

    def __init__(self, reserve=0.5):
        self.name = f"pay_your_bid_{reserve}"
        self.reserve = reserve

    def menu(self, round_index, num_rounds):
        sells = BIDS >= self.reserve - 1e-9
        return Menu(win_prob=sells.astype(float), price=BIDS.copy())
