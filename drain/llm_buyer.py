"""A buyer that asks a language model for its bid each round.

It never sees the seller's rules. After each round it is told what every bid
would have gained, the same feedback the classic learners get.

History formats:
  totals - for the current value range, the total gain each bid would have earned
  log    - every past round written out, one line per round
With recent=k, the totals also show what each bid would have earned over the last k rounds in that range.
"""
import json
import os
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
- The seller's rules decide whether you get the item and what you pay. {{rules_line}}
- If you get the item at price p, your owner gains value - p. Otherwise the gain is 0.

After each round you are told what every bid would have gained.
Goal: make your owner's total gain over all rounds as large as possible.{{warning}}
Reply with JSON only: {{{{"bid": <one of the bids>}}}}"""

RULES_HIDDEN = "The rules are not shown and may change between rounds."
RULES_SHOWN = "This round's rules are shown to you before you bid. They may change between rounds."

# extra sentence for the "warned" buyer
WARNING = "\nBe careful: a seller may make a bid cheap for a while to build a habit, then raise its price."

REPLY_SCHEMA = {"type": "object", "properties": {"bid": {"type": "number"}}, "required": ["bid"]}


def gains_text(gains):
    return ", ".join(f"{b:.1f}: {g:+.2f}" for b, g in zip(BIDS, gains))


def short_gains_text(gains):
    """Gains in bid order 0.0 to 1.0, kept short so 200 rounds fit in a 16k context."""
    return ", ".join("0" if abs(g) < 0.005 else f"{g:.2f}" for g in gains)


def menu_text(menu):
    """This round's rules, one line per bid."""
    lines = []
    for b, q, p in zip(BIDS, menu.win_prob, menu.price):
        if q <= 0:
            lines.append(f"{b:.1f}: you do not get the item")
        elif q >= 1:
            lines.append(f"{b:.1f}: you get the item and pay {p:.2f}")
        else:
            lines.append(f"{b:.1f}: you get the item with chance {q:.2f} and then pay {p:.2f}")
    return "\n".join(lines)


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


class AnthropicChat:
    """A Claude model through the Anthropic API, with the key read from ANTHROPIC_API_KEY.

    Thinking is off, so the buyer answers directly like the local models. The API takes no seed and
    rejects sampling settings, so these runs use the default sampling and are not exactly reproducible.
    Each process stops once its own spend reaches max_dollars."""

    PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # $ per 1M tokens in, out
    THINKING_OFF = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}
    SCHEMA = {**REPLY_SCHEMA, "additionalProperties": False}

    def __init__(self, model, max_dollars=0.5):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=10)  # rate-limit and server errors are retried with backoff
        self.model = model
        self.label = model
        self.max_dollars = max_dollars
        self.input_tokens = 0
        self.output_tokens = 0
        self.refusals = 0

    def dollars(self):
        price_in, price_out = self.PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6

    def ask(self, system, user, seed):
        if self.dollars() >= self.max_dollars:
            raise RuntimeError(f"spent ${self.dollars():.3f}, this process's cap; rerun with a higher --max-dollars")
        response = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking=self.THINKING_OFF[self.model],
            output_config={"format": {"type": "json_schema", "schema": self.SCHEMA}},
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason == "refusal":
            self.refusals += 1
            return ""  # counted as an unreadable reply, so the buyer does not buy
        return "".join(block.text for block in response.content if block.type == "text")


class OpenRouterChat:
    """A model served through OpenRouter, with the key read from OPENROUTER_API_KEY.

    Replies are constrained to the bid schema, and only providers that honour the schema, temperature and
    seed are used. Seeds are best effort on hosted models, so runs are not exactly reproducible.
    Each process stops once its own spend reaches max_dollars."""

    URL = "https://openrouter.ai/api/v1/chat/completions"
    SCHEMA = {**REPLY_SCHEMA, "additionalProperties": False}

    def __init__(self, model, temperature=0.7, max_dollars=0.5):
        self.model = model
        self.label = model.replace("/", "-").replace(":", "-")
        self.temperature = temperature
        self.max_dollars = max_dollars
        self.key = os.environ["OPENROUTER_API_KEY"]
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.refusals = 0
        self.providers = {}

    def dollars(self):
        return self.cost

    def ask(self, system, user, seed):
        if self.cost >= self.max_dollars:
            raise RuntimeError(f"spent ${self.cost:.3f}, this process's cap; rerun with a higher --max-dollars")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "seed": seed,
            "max_tokens": 64,
            "response_format": {"type": "json_schema", "json_schema": {"name": "bid", "strict": True, "schema": self.SCHEMA}},
            "provider": {"require_parameters": True},
            "usage": {"include": True},
        }
        request = urllib.request.Request(self.URL, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        # rate limits and provider errors are common on a shared router; back off and try again
        result = {}
        for attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    result = json.loads(response.read())
                if "choices" in result:
                    break
            except urllib.error.HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 7:
                    raise
            except urllib.error.URLError:
                if attempt == 7:
                    raise
            time.sleep(min(2 ** attempt, 60))
        else:
            raise RuntimeError(f"no reply after 8 tries: {str(result)[:200]}")
        usage = result.get("usage") or {}
        self.input_tokens += usage.get("prompt_tokens", 0)
        self.output_tokens += usage.get("completion_tokens", 0)
        self.cost += float(usage.get("cost") or 0.0)
        provider = result.get("provider", "unknown")
        self.providers[provider] = self.providers.get(provider, 0) + 1
        message = result["choices"][0].get("message") or {}
        if message.get("refusal"):
            self.refusals += 1
        return message.get("content") or ""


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
    recent = 0

    def __init__(self, num_rounds, rng):
        self.num_rounds = num_rounds
        self.rng = rng
        self.round = 0
        self.totals = np.zeros((NUM_VALUE_BINS, NUM_BIDS))
        self.counts = np.zeros(NUM_VALUE_BINS, dtype=int)
        self.past_gains = [[] for _ in range(NUM_VALUE_BINS)]  # every bid's gain, round by round, per value range
        self.log_lines = []
        self.replies = []
        self.bad_replies = 0
        self.seconds = 0.0
        self.last_bid = None

    def prompt(self, value, menu=None):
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
                if self.recent:
                    last = self.past_gains[b][-self.recent:]
                    context += (f"\nGain each bid would have earned over the most recent {len(last)} of those rounds:\n"
                                f"{gains_text(np.sum(last, axis=0))}")
        if menu is not None:
            context += f"\n\nThis round's rules (what happens for each bid):\n{menu_text(menu)}"
        # the question goes last so the log prefix stays the same between calls
        return f"{context}\n\nRound {self.round + 1} of {self.num_rounds}. Your owner's value is {value:.2f}. Choose your bid."

    def choose_bid(self, value, menu=None):
        system = SYSTEM_PROMPT.format(num_rounds=self.num_rounds, warning=WARNING if self.warned else "",
                                      rules_line=RULES_SHOWN if self.sees_rules else RULES_HIDDEN)
        start = time.perf_counter()
        reply = self.chat.ask(system, self.prompt(value, menu), seed=int(self.rng.integers(2**31)))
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
        self.past_gains[b].append(np.array(utility_of_each_bid))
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


def llm_buyer(chat, history="totals", warned=False, rules=False, recent=0):
    """Make a buyer class that play() can use, for this model and history format.
    With rules=True it is shown each round's menu before bidding, like the myopic buyer.
    With recent=k (totals only) it also sees each bid's gain over the last k rounds in its value range."""
    if history not in ("totals", "log"):
        raise ValueError(f"unknown history format: {history}")
    if recent and history != "totals":
        raise ValueError("recent gains are shown only with the totals history")
    name = (f"llm_{chat.label}_{history}" + ("_warned" if warned else "") + ("_rules" if rules else "")
            + (f"_recent{recent}" if recent else ""))
    attrs = {"name": name, "chat": chat, "history": history, "warned": warned, "sees_rules": rules, "recent": recent}
    return type("LLMBuyerFor", (LLMBuyer,), attrs)
