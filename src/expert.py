"""The Expert's single calls (v5). Its other role, taking over the worker's own history when the
worker is stuck or after a failed grading, runs inside the worker loop (SubAgent.expert_turns),
so it sees everything the worker saw.

- plan_check(...): at the plan checkpoint. Sees the task, the survey, the related tests, the plan the
  worker wrote with full context, and the changes so far -> short advice for the worker.
- review(...):     before grading. Sees the task, the survey, the related tests and their latest
  result, the worker's summary and the diff -> APPROVE, or REVISE with points.
"""

import re
from dataclasses import dataclass

from . import config, prompts


@dataclass
class Review:
    approve: bool
    points: str
    ok: bool


def _field(text: str, name: str, following: tuple) -> str:
    stop = "|".join(following)
    pattern = rf"{name}:\s*(.*?)(?=\n\s*(?:{stop}):|\Z)" if stop else rf"{name}:\s*(.*)"
    m = re.search(pattern, text, re.S | re.I)
    return m.group(1).strip() if m else ""


def _cut(diff: str) -> str:
    if len(diff) > config.EXPERT_DIFF_CHARS:
        return diff[:config.EXPERT_DIFF_CHARS] + f"\n... [diff cut: {len(diff)} characters in total]"
    return diff


def _call(llm, trace, kind: str, system: str, user: str) -> str:
    limits = config.ROLES["expert"]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    max_tokens = limits["max_tokens"]
    text = ""
    for _ in range(2):
        msg, finish, _it = llm.chat(limits["tier"], messages, trace, f"expert_{kind}", max_tokens=max_tokens)
        text = msg.content or ""
        if text.strip() or finish != "length":
            break
        max_tokens *= 2       # reasoning used the whole budget before any answer: one longer try
    return text


def parse_review(text: str) -> Review:
    text = text or ""
    verdict = _field(text, "VERDICT", ("POINTS",)).upper()
    points = _field(text, "POINTS", ())
    approve = verdict.startswith("APPROVE") or (not verdict and not points)
    if points.strip().lower().rstrip(".") in ("none", "the word none"):
        points = ""
    return Review(approve, points or ("" if approve else text.strip()), ok=bool(text.strip()))


def plan_check(llm, trace, task, survey, tests, plan, diff) -> str:
    text = _call(llm, trace, "plan", prompts.EXPERT_PLAN_SYSTEM,
                 prompts.expert_plan_check(task, survey, tests, plan, _cut(diff)))
    trace.stat("expert", what="plan_check", chars=len(text), ok_verdict=text.strip().upper().startswith("OK"))
    return text.strip()


def review(llm, trace, task, survey, tests, last_test, diff, summary) -> Review:
    text = _call(llm, trace, "review", prompts.EXPERT_REVIEW_SYSTEM,
                 prompts.expert_review(task, survey, tests, last_test, _cut(diff), summary))
    r = parse_review(text)
    trace.stat("expert", what="review", approve=r.approve, ok=r.ok, chars=len(text))
    return r
