"""One chat-completions call to the course API: retries, cost, trace and stats.

The OpenAI client is shared by every thread (it is thread-safe). Retries are ours, not the
client's, so each one lands in the trace as api_retry.
"""

import os
import random
import time

from . import config
from .state import cost_usd

RETRY_BACKOFF_S = [2, 4, 8, 16, 32, 60]
REQUEST_TIMEOUT_S = 300   # a stalled request (e.g. across a laptop sleep) is retried after this


class BudgetExhausted(Exception):
    """The course API refused because the account's budget is used up."""


class LLM:
    def __init__(self, state):
        from openai import OpenAI     # installed in the agent container

        self.state = state
        self.client = OpenAI(base_url=os.environ["CS2680_BASE_URL"], api_key=os.environ["CS2680_API_KEY"],
                             timeout=REQUEST_TIMEOUT_S, max_retries=0)

    def chat(self, tier: str, messages: list, trace, role: str, *, tools=None,
             max_tokens: int = 8192, temperature=None):
        """Returns (message, finish_reason, iteration). Raises BudgetExhausted, or the API
        error if a request is invalid (e.g. the context is too long)."""
        import openai

        iteration = trace.next_iteration()
        model = config.model_id(tier)
        kwargs = dict(model=model, messages=messages, max_tokens=max_tokens)
        if tools:
            kwargs["tools"] = tools
        if temperature is not None:
            kwargs["temperature"] = temperature

        for attempt in range(len(RETRY_BACKOFF_S) + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except openai.BadRequestError:
                raise
            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                    openai.InternalServerError, openai.APIStatusError) as e:
                msg = str(e)
                if isinstance(e, openai.APIStatusError) and e.status_code in (402, 429) and "budget" in msg.lower():
                    raise BudgetExhausted(msg)
                if isinstance(e, openai.APIStatusError) and e.status_code < 500 and e.status_code != 429:
                    raise
                if attempt == len(RETRY_BACKOFF_S):
                    raise
                backoff = RETRY_BACKOFF_S[attempt] * (1 + 0.2 * random.random())
                trace.api_retry(iteration, f"{type(e).__name__}: {msg[:300]}", round(backoff, 1))
                time.sleep(backoff)

        latency = time.time() - t0
        usage = resp.usage
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        usd = cost_usd(tier, prompt, cached, completion)
        self.state.budget.add(usd)

        trace.api_request(iteration, prompt, completion, getattr(usage, "total_tokens", None), model)
        choice = resp.choices[0]
        trace.stat("model", iteration=iteration, role=role, tier=tier, served_model=resp.model,
                   prompt=prompt, cached=cached, completion=completion, usd=round(usd, 6),
                   latency_s=round(latency, 2), finish_reason=choice.finish_reason)
        return choice.message, choice.finish_reason, iteration
