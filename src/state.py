"""Run-wide state shared by every task thread: estimated spend and the run clock."""

import threading
import time

from . import config


class Budget:
    """Estimated USD spent so far, priced from each response's usage."""

    def __init__(self):
        self._lock = threading.Lock()
        self.spent = 0.0

    def add(self, usd: float):
        with self._lock:
            self.spent += usd

    def below(self, usd: float) -> bool:
        with self._lock:
            return self.spent < usd


class Clock:
    """Seconds since the first task was opened (the dispatcher's 4-hour clock starts then)."""

    def __init__(self):
        self.t0 = None

    def start(self):
        if self.t0 is None:
            self.t0 = time.time()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.time() - self.t0

    def before(self, seconds: float) -> bool:
        return self.elapsed() < seconds


def cost_usd(tier: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    price_in, price_cached, price_out = config.PRICES[tier]
    fresh = max(prompt_tokens - cached_tokens, 0)
    return (fresh * price_in + cached_tokens * price_cached + completion_tokens * price_out) / 1e6


class RunState:
    def __init__(self):
        self.budget = Budget()
        self.clock = Clock()
        self.stopped = threading.Event()     # set when the dispatcher ends the run
        self.tasks_opened = 0

    def on_pace(self) -> bool:
        """Spend so far is within PACE_USD_PER_TASK per task opened (v9: gates the retry, if on)."""
        if not config.PACE_LIMIT:
            return True
        return self.budget.below(config.PACE_USD_PER_TASK * max(self.tasks_opened, 1))

    # === FEATURE 4: time and cost limits: run-wide guards (retries < $8.50, calls < $9.50, wrap-up 3h45) ===
    def may_retry(self) -> bool:
        return (self.may_call_model() and self.budget.below(config.RETRY_BELOW_USD)
                and self.clock.before(config.NO_RETRY_AFTER_S))

    def may_escalate(self) -> bool:
        return self.may_retry() and self.budget.below(config.ESCALATE_BELOW_USD)

    # FEATURE 4: checked before every model call: none at or above $9.50 spent or after the 3h45 wrap-up
    def may_call_model(self) -> bool:
        return (not self.stopped.is_set() and self.budget.below(config.STOP_CALLS_AT_USD)
                and self.clock.before(config.FINISH_ALL_AT_S))
