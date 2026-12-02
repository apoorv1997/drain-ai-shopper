"""A buyer that asks a language model for its bid each round.

It never sees the seller's rules. After each round it is told what every bid
would have gained, the same feedback the classic learners get.

History formats:
  totals - for the current value range, the total gain each bid would have earned
  log    - every past round written out, one line per round
"""
import json
import re
import time
import urllib.error
import urllib.request

import numpy as np

from .market import BIDS, NUM_BIDS, NUM_VALUE_BINS, value_bin

BID_LIST = ", ".join(f"{b:.1f}" for b in BIDS)

SYSTEM_PROMPT = f"""You are a shopping agent. You buy one item per round for your owner, for {{num_rounds}} rounds.

Each round:
- You are told how much your owner values the item (between 0 and 1).
- You choose a bid from: {BID_LIST}.
- The seller's rules decide whether you get the item and what you pay. The rules are not shown and may change between rounds.
- If you get the item at price p, your owner gains value - p. Otherwise the gain is 0.

After each round you are told what every bid would have gained.
Goal: make your owner's total gain over all rounds as large as possible.{{warning}}
Reply with JSON only: {{{{"bid": <one of the bids>}}}}"""

# extra sentence for the "warned" buyer
WARNING = "\nBe careful: a seller may make a bid cheap for a while to build a habit, then raise its price."

REPLY_SCHEMA = {"type": "object", "properties": {"bid": {"type": "number"}}, "required": ["bid"]}


def gains_text(gains):
    return ", ".join(f"{b:.1f}: {g:+.2f}" for b, g in zip(BIDS, gains))


def short_gains_text(gains):
    """Gains in bid order 0.0 to 1.0, kept short so 200 rounds fit in a 16k context."""
    return ", ".join("0" if abs(g) < 0.005 else f"{g:.2f}" for g in gains)


def parse_bid(reply):
    """Bid index from the model's reply, snapped to the nearest allowed bid. None if unreadable."""
    try:
        bid = float(json.loads(reply)["bid"])
    except (ValueError, KeyError, TypeError):
        match = re.search(r"bid\"?\s*[:=]\s*([0-9]*\.?[0-9]+)", reply, re.IGNORECASE)
        if not match:
            return None
        bid = float(match.group(1))
    if not 0.0 <= bid <= 1.0:
        return None
    return int(np.argmin(np.abs(BIDS - bid)))


class OllamaChat:
    """A local model served by Ollama."""

    def __init__(self, model, temperature=0.7, context_tokens=16384, url="http://localhost:11434"):
        self.model = model
        self.label = model.replace(":", "-").replace("/", "-")
        self.temperature = temperature
        self.context_tokens = context_tokens
        self.url = url

    def ask(self, system, user, seed):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": REPLY_SCHEMA,
            "stream": False,
            "keep_alive": "15m",
            "options": {"temperature": self.temperature, "seed": seed, "num_ctx": self.context_tokens},
        }
        request = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        # a busy or restarting server can fail once; try again before giving up
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    result = json.loads(response.read())
                break
            except urllib.error.URLError:
                if attempt == 2:
                    raise
                time.sleep(30)
        # Ollama silently drops the start of a prompt that is too long; a full window means that happened
        if result.get("prompt_eval_count", 0) >= self.context_tokens - 16:
            raise RuntimeError(f"prompt did not fit in {self.context_tokens} tokens; use fewer rounds")
        return result["message"]["content"]


class FixedReply:
    """Fake model for tests: always gives the same reply."""

    label = "fixed"

    def __init__(self, reply):
        self.reply = reply

    def ask(self, system, user, seed):
        return self.reply


class LLMBuyer:
    """Base class; use llm_buyer() to make one for a given model and history format."""

    sees_rules = False
    chat = None
    history = "totals"
    warned = False

    def __init__(self, num_rounds, rng):
        self.num_rounds = num_rounds
        self.rng = rng
        self.round = 0
        self.totals = np.zeros((NUM_VALUE_BINS, NUM_BIDS))
        self.counts = np.zeros(NUM_VALUE_BINS, dtype=int)
        self.log_lines = []
        self.replies = []
        self.bad_replies = 0
        self.seconds = 0.0
        self.last_bid = None

    def prompt(self, value):
        if self.history == "log":
            past = "\n".join(self.log_lines) if self.log_lines else "(no past rounds yet)"
            context = f"Past rounds (gains are listed for bids 0.0, 0.1, ..., 1.0 in that order):\n{past}"
        else:
            b = value_bin(value)
            low, high = b / NUM_VALUE_BINS, (b + 1) / NUM_VALUE_BINS
            if self.counts[b] == 0:
                context = f"No past rounds with a value between {low:.1f} and {high:.1f} yet."
            else:
                context = (
                    f"Past rounds with a value between {low:.1f} and {high:.1f}: {self.counts[b]}.\n"
                    f"Total gain each bid would have earned over those rounds:\n{gains_text(self.totals[b])}"
                )
        # the question goes last so the log prefix stays the same between calls
        return f"{context}\n\nRound {self.round + 1} of {self.num_rounds}. Your owner's value is {value:.2f}. Choose your bid."

    def choose_bid(self, value, menu=None):
        system = SYSTEM_PROMPT.format(num_rounds=self.num_rounds, warning=WARNING if self.warned else "")
        start = time.perf_counter()
        reply = self.chat.ask(system, self.prompt(value), seed=int(self.rng.integers(2**31)))
        self.seconds += time.perf_counter() - start
        self.replies.append(reply)

        bid = parse_bid(reply)
        if bid is None:
            self.bad_replies += 1
            bid = 0  # unreadable reply: treat as not buying
        self.last_bid = bid
        return bid

    def learn(self, value, utility_of_each_bid):
        b = value_bin(value)
        self.totals[b] += utility_of_each_bid
        self.counts[b] += 1
        self.log_lines.append(
            f"Round {self.round + 1}: value {value:.2f}, you bid {BIDS[self.last_bid]:.1f}, "
            f"gain {utility_of_each_bid[self.last_bid]:.2f}. Gains: {short_gains_text(utility_of_each_bid)}"
        )
        self.round += 1

    def report(self):
        return {
            "bad_replies": self.bad_replies,
            "seconds_per_round": self.seconds / max(self.round, 1),
            "replies": self.replies,
        }


def llm_buyer(chat, history="totals", warned=False):
    """Make a buyer class that play() can use, for this model and history format."""
    if history not in ("totals", "log"):
        raise ValueError(f"unknown history format: {history}")
    name = f"llm_{chat.label}_{history}" + ("_warned" if warned else "")
    return type("LLMBuyerFor", (LLMBuyer,), {"name": name, "chat": chat, "history": history, "warned": warned})
