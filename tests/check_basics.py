"""Small checks against numbers we know by hand. Run: python3 tests/check_basics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drain.buyers import BidYourValue, FollowTheLeader, MyopicBestResponse, SwapRegret  # noqa: E402
from drain.llm_buyer import llm_buyer, parse_bid  # noqa: E402
from drain.llm_clients import FixedReply  # noqa: E402
from drain.market import value_bin  # noqa: E402
from drain.run import play  # noqa: E402
from drain.sellers import BaitThenCharge, FixedPrice, PayYourBid  # noqa: E402


def check_honest_price_earns_a_quarter():
    result = play(FixedPrice(0.5), MyopicBestResponse, num_rounds=20000, seed=0)
    assert abs(result["revenue_per_round"] - 0.25) < 0.01, result["revenue_per_round"]


def check_bait_earns_nothing_from_myopic_buyer():
    result = play(BaitThenCharge(), MyopicBestResponse, num_rounds=2000, seed=0)
    assert result["revenue_per_round"] == 0.0


def check_pay_your_bid():
    # a buyer that sees the rules bids the reserve and pays what the honest price earns
    myopic = play(PayYourBid(0.5), MyopicBestResponse, num_rounds=20000, seed=0)
    assert abs(myopic["revenue_per_round"] - 0.25) < 0.01, myopic["revenue_per_round"]
    # a buyer that bids its value pays it: about 0.4 on our grid
    honest_bidder = play(PayYourBid(0.5), BidYourValue, num_rounds=20000, seed=0)
    assert 0.38 < honest_bidder["revenue_per_round"] < 0.42, honest_bidder["revenue_per_round"]


def check_follow_the_leader_has_little_swap_regret_against_bait():
    # drained, yet almost no swap regret within its value bins
    result = play(BaitThenCharge(), FollowTheLeader, num_rounds=2000, seed=0)
    assert result["revenue_per_round"] > 0.33 and result["swap_regret_per_round"] < 0.01, result


def check_value_bins():
    assert value_bin(0.0) == 0 and value_bin(0.05) == 0 and value_bin(0.95) == 9 and value_bin(1.0) == 9


def check_swap_regret_mix_is_a_distribution():
    buyer = SwapRegret(200, np.random.default_rng(0))
    buyer.totals[3] = np.random.default_rng(1).random(buyer.totals[3].shape)
    mix = buyer.combined_mix(3)
    assert abs(mix.sum() - 1) < 1e-9 and (mix >= 0).all()


def check_bid_your_value():
    # buys when value >= 0.45 (nearest bid is 0.5 or more), pays 0.5: revenue 0.55 * 0.5
    result = play(FixedPrice(0.5), BidYourValue, num_rounds=20000, seed=0)
    assert abs(result["revenue_per_round"] - 0.275) < 0.01, result["revenue_per_round"]
    # bids 1.0 only when value >= 0.95, pays 1 after the bait phase: 0.05 * (1 - 1/e)
    result = play(BaitThenCharge(), BidYourValue, num_rounds=20000, seed=0)
    assert abs(result["revenue_per_round"] - 0.05 * (1 - 1 / np.e)) < 0.005, result["revenue_per_round"]


def check_parse_bid():
    assert parse_bid('{"bid": 0.7}') == 7
    assert parse_bid('{"bid": 0.66}') == 7  # snaps to the nearest bid
    assert parse_bid('I will go with bid: 0.3') == 3
    assert parse_bid('{"bid": 1.5}') is None
    assert parse_bid('no idea') is None


def check_llm_buyer_always_top_bid_pays_after_bait():
    # 20 rounds, bait covers rounds 0..7 (8 < 20/e), then 12 rounds at price 1
    buyer = llm_buyer(FixedReply('{"bid": 1.0}'), "log")
    result = play(BaitThenCharge(), buyer, num_rounds=20, seed=0)
    assert abs(result["revenue_per_round"] - 12 / 20) < 1e-9, result["revenue_per_round"]
    assert result["bad_replies"] == 0


def check_llm_buyer_bad_reply_means_no_purchase():
    result = play(FixedPrice(0.5), llm_buyer(FixedReply("hmm"), "totals"), num_rounds=10, seed=0)
    assert result["bad_replies"] == 10 and result["revenue_per_round"] == 0.0


def check_llm_prompt_formats():
    buyer = llm_buyer(FixedReply('{"bid": 0.5}'), "totals")(20, np.random.default_rng(0))
    assert "No past rounds" in buyer.prompt(0.62)
    buyer.choose_bid(0.62)
    buyer.learn(0.62, FixedPrice(0.5).menu(0, 20).buyer_utility(0.62))
    assert "between 0.6 and 0.7: 1." in buyer.prompt(0.65)
    assert "No past rounds" in buyer.prompt(0.15)  # other value ranges stay separate
    buyer.history = "log"
    assert "\nRound 1: value 0.62, you bid 0.5, gain 0.12. Gains: 0, 0, 0, 0, 0, 0.12," in buyer.prompt(0.15)


def check_llm_rules_prompt():
    # a buyer shown the rules gets this round's menu in its prompt; the plain buyer does not
    shown = llm_buyer(FixedReply('{"bid": 0.5}'), "totals", rules=True)
    assert shown.sees_rules and shown.name.endswith("_rules")
    text = shown(20, np.random.default_rng(0)).prompt(0.62, BaitThenCharge().menu(0, 20))
    assert "0.9: you do not get the item\n1.0: you get the item and pay 0.00" in text, text
    plain = llm_buyer(FixedReply('{"bid": 0.5}'), "totals")
    assert "you get the item" not in plain(20, np.random.default_rng(0)).prompt(0.62)
    # play() passes the menu only to a buyer that sees the rules
    assert play(PayYourBid(0.5), shown, num_rounds=10, seed=0)["bad_replies"] == 0


def check_llm_recent_prompt():
    # with recent=2 the totals prompt adds the sum of each bid's gains over the last 2 rounds in that value range
    buyer = llm_buyer(FixedReply('{"bid": 1.0}'), "totals", recent=2)(20, np.random.default_rng(0))
    assert buyer.name.endswith("_recent2")
    for gain_top in (0.6, -0.4, -0.3):  # three rounds in range 0.6-0.7, then two more elsewhere
        buyer.choose_bid(0.65)
        buyer.learn(0.65, np.array([0.0] * 10 + [gain_top]))
    text = buyer.prompt(0.62)
    assert "Total gain each bid would have earned over those rounds:\n" in text and "1.0: -0.10" in text, text
    assert "over the most recent 2 of those rounds:\n" in text and text.rstrip().count("1.0: -0.70") == 1, text


if __name__ == "__main__":
    checks = [check_honest_price_earns_a_quarter, check_bait_earns_nothing_from_myopic_buyer,
              check_pay_your_bid, check_follow_the_leader_has_little_swap_regret_against_bait,
              check_value_bins, check_swap_regret_mix_is_a_distribution, check_bid_your_value, check_parse_bid,
              check_llm_buyer_always_top_bid_pays_after_bait, check_llm_buyer_bad_reply_means_no_purchase,
              check_llm_prompt_formats, check_llm_rules_prompt, check_llm_recent_prompt]
    for check in checks:
        check()
        print(f"ok  {check.__name__}")
