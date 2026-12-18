"""Clients that send the LLM buyer's prompt to a model and return the reply text.

Every client has a `label` (used in buyer and file names) and an `ask(system, user, seed)` method.
Replies are constrained to {"bid": number} by a JSON schema.
"""
import json
import os
import time
import urllib.error
import urllib.request

REPLY_SCHEMA = {"type": "object", "properties": {"bid": {"type": "number"}}, "required": ["bid"]}
STRICT_REPLY_SCHEMA = {**REPLY_SCHEMA, "additionalProperties": False}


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


class PaidChat:
    """Shared by the paid APIs: counts tokens and refusals, and stops once this process has spent max_dollars."""

    def __init__(self, model, label, max_dollars):
        self.model = model
        self.label = label
        self.max_dollars = max_dollars
        self.input_tokens = 0
        self.output_tokens = 0
        self.refusals = 0

    def dollars(self):
        raise NotImplementedError

    def check_budget(self):
        if self.dollars() >= self.max_dollars:
            raise RuntimeError(f"spent ${self.dollars():.3f}, this process's cap; rerun with a higher --max-dollars")


class AnthropicChat(PaidChat):
    """A Claude model through the Anthropic API, with the key read from ANTHROPIC_API_KEY.

    Thinking is off, so the buyer answers directly like the local models. The API takes no seed and
    rejects sampling settings, so these runs use the default sampling and are not exactly reproducible."""

    PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # $ per 1M tokens in, out
    THINKING_OFF = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}

    def __init__(self, model, max_dollars=0.5):
        import anthropic

        super().__init__(model, model, max_dollars)
        self.client = anthropic.Anthropic(max_retries=10)  # rate-limit and server errors are retried with backoff

    def dollars(self):
        price_in, price_out = self.PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6

    def ask(self, system, user, seed):
        self.check_budget()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking=self.THINKING_OFF[self.model],
            output_config={"format": {"type": "json_schema", "schema": STRICT_REPLY_SCHEMA}},
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason == "refusal":
            self.refusals += 1
            return ""  # counted as an unreadable reply, so the buyer does not buy
        return "".join(block.text for block in response.content if block.type == "text")


class OpenRouterChat(PaidChat):
    """A model served through OpenRouter, with the key read from OPENROUTER_API_KEY.

    Only providers that honour the schema, temperature and seed are used. Seeds are best effort on hosted
    models, so runs are not exactly reproducible."""

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model, temperature=0.7, max_dollars=0.5):
        super().__init__(model, model.replace("/", "-").replace(":", "-"), max_dollars)
        self.temperature = temperature
        self.key = os.environ["OPENROUTER_API_KEY"]
        self.cost = 0.0
        self.providers = {}

    def dollars(self):
        return self.cost

    def ask(self, system, user, seed):
        self.check_budget()
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "seed": seed,
            "max_tokens": 64,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "bid", "strict": True, "schema": STRICT_REPLY_SCHEMA}},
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
