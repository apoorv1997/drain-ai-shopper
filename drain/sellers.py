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


def seller_from_spec(spec):
    """'honest' is a posted price of 0.5; 'bait:0.2' gives the top bid free for the first 20% of rounds,
    then charges 1; 'bait:0.37:0.6' charges 0.6 instead; 'paybid:0.5' makes the buyer pay its bid,
    with a reserve of 0.5. A free share of 0.37 means exactly 1/e."""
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


def seller_from_name(name):
    """The seller behind a saved run's name, such as bait_then_charge_0.37 or bait_then_charge_0.37_at_0.6."""
    if name.startswith("fixed_price_"):
        return FixedPrice(float(name.removeprefix("fixed_price_")))
    if name.startswith("pay_your_bid_"):
        return PayYourBid(float(name.removeprefix("pay_your_bid_")))
    share_text, _, charge = name.removeprefix("bait_then_charge_").partition("_at_")
    share = 1 / np.e if share_text == "0.37" else float(share_text)
    return BaitThenCharge(share, float(charge) if charge else 1.0)
