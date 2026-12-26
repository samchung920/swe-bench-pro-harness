"""A subagent: one mini-swe-agent-style loop with its own message list, tier and limits.

The loop: call the model with the whole history, run every bash call in its reply, append
one tool message per call, repeat. The history is only ever appended to, so each request
shares its prefix with the last one and the provider can serve it from cache.

It ends when the model calls `echo TASK_DONE` (after an optional finish gate), or on a limit:
steps, wall time, the run-wide guards, repeated identical commands, or replies with no
usable tool call.
"""

import json
import re
import time
from collections import Counter
from dataclasses import dataclass

from . import config, prompts
from .tools import BASH_TOOL

DONE_RE = re.compile(r"""^\s*echo\s+['"]?TASK_DONE['"]?\s*;?\s*$""")


@dataclass
class Result:
    exit_reason: str      # done | step_limit | wall_limit | run_guard | stalled | format_errors | bad_request
    summary: str
    steps: int


class SubAgent:
    def __init__(self, llm, shell, state, trace, role: str, system: str, user: str, finish_gate=None,
                 closing: str = "", after_step=None, label: str = "", overrides: dict = None):
        self.llm, self.shell, self.state, self.trace = llm, shell, state, trace
        self.role = label or role          # the name in the trace/stats; limits come from config.ROLES[role]
        self.limits = {**config.ROLES[role], **(overrides or {})}
        self.tier = self.limits["tier"]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.finish_gate = finish_gate     # (reply text) -> message to send back instead of finishing, or None
        self.closing = closing             # asks for the summary/report when the agent ends without one
        self.after_step = after_step       # (agent) -> note to append to the last tool result, or None;
                                           # may also set agent.stop_reason or start expert turns
        self.stop_reason = ""              # set by after_step to end the run early
        self.expert_turns = 0              # while > 0, replies come from the Expert on this same history
        self.steps = 0
        self.repeat_warned = False         # the last step triggered a repeat warning
        self.repeats = Counter()
        self.stalled = False

    # === FEATURE 1: the Expert's loop (one model, one conversation) ===
    # Call the model, run every bash call in its reply, append the results, repeat; ends on
    # echo TASK_DONE (after the finish gate) or a limit.
    # === FEATURE 3: cheap steps (1/3): prompt caching ===
    # The history is only ever appended to, so each request starts with the previous one and the
    # API serves that part from cache (~95% of input, at 1/20 of the price).
    def run(self, max_steps: int = None, wall_s: float = None) -> Result:
        import openai     # installed in the agent container

        max_steps = max_steps or self.limits["max_steps"]
        deadline = time.time() + (wall_s or self.limits["wall_s"])
        step_cap = self.steps + max_steps
        max_tokens = self.limits["max_tokens"]
        format_errors = 0
        warned = set()
        warn_at = min(config.WARN_STEPS_LEFT, max(2, max_steps // 4))

        # ---------- one step of the loop (repeats until done or a limit) ----------
        while True:
            if self.stop_reason:            # stopped from outside (e.g. another worker solved the task)
                return Result(self.stop_reason, "", self.steps)
            # FEATURE 4: stop at the step limit (40), the time limit (10 min) or the run-wide spend guard ($9.50)
            if self.steps >= step_cap:
                return self._end("step_limit")
            if time.time() >= deadline:
                return self._end("wall_limit")
            if not self.state.may_call_model():
                return self._end("run_guard")

            # shorten old tool outputs only past ~80k tokens (rare), so the cached beginning normally never changes
            self._compact_if_needed()
            # (a) call the model with the WHOLE conversation so far; the unchanged beginning is served from
            # cache, so only the newest messages cost full price (FEATURE 3)
            expert_turn = self.expert_turns > 0
            try:
                if expert_turn:
                    msg, finish, it = self.llm.chat("expert", self.messages, self.trace, self.role + "@expert",
                                                    tools=[BASH_TOOL], max_tokens=config.EXPERT_TURN_MAX_TOKENS)
                else:
                    msg, finish, it = self.llm.chat(self.tier, self.messages, self.trace, self.role,
                                                    tools=[BASH_TOOL], max_tokens=max_tokens,
                                                    temperature=self.limits.get("temperature"))
            except openai.BadRequestError as e:
                self.trace.stat("error", role=self.role, error=str(e)[:500])
                return self._end("bad_request")
            self.steps += 1
            if expert_turn:
                self.expert_turns -= 1
            calls = msg.tool_calls or []

            # a reply with no bash call: ask again (3 in a row ends the attempt)
            if not calls:
                format_errors += 1
                if finish == "length":
                    # A reply cut off mid-thought: drop it, say so, and allow a longer one once.
                    max_tokens = config.RETRY_MAX_TOKENS
                    self.messages.append({"role": "user", "content":
                        "Your previous reply hit the output limit before it made a tool call, so it was "
                        "discarded. Think briefly, then make a bash call."})
                else:
                    if msg.content:
                        self.messages.append({"role": "assistant", "content": msg.content})
                    self.messages.append({"role": "user", "content":
                        "Every reply must include at least one bash tool call. If the task is complete, "
                        "write your summary or report and call bash with exactly: echo TASK_DONE"})
                if format_errors >= config.MAX_FORMAT_ERRORS:
                    return self._end("format_errors")
                continue

            format_errors = 0
            max_tokens = self.limits["max_tokens"]
            # (b) append the model's reply to the end of the conversation (append-only: nothing earlier changes)
            self.messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name, "arguments": c.function.arguments}}
                               for c in calls],
            })

            finished = False
            self.repeat_warned = False
            self.reply_text = (msg.content or "").strip()     # the finishing reply's summary, for the gate
            # (c) run every bash call in the reply, in order, in the task's container; append each output
            # === FEATURE 3: cheap steps (2/3): the reply's tool calls run in order: several actions for one model call ===
            for c in calls:
                if finished:
                    obs = "Not run: the task was already submitted."
                else:
                    obs, finished = self._handle(c, it)
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": obs})
            # the Expert ran echo TASK_DONE and the finish gate accepted: the attempt is over
            if finished:
                return self._with_summary(Result("done", (msg.content or "").strip(), self.steps))
            if self.stalled:
                return self._end("stalled")
            if expert_turn and self.expert_turns == 0:
                self.messages[-1]["content"] += "\n" + prompts.HANDBACK
            # auto-test: after an edit the harness reruns the related tests and attaches the result (no model step)
            if self.after_step:
                note = self.after_step(self)
                if note:
                    self.messages[-1]["content"] += "\n" + note
                if self.stop_reason:
                    return self._end(self.stop_reason)
            # FEATURE 4: near the limit, a note tells the Expert how many replies and minutes are left
            self._warn_budget(step_cap - self.steps, deadline - time.time(), warned, warn_at)

    # === FEATURE 4: time and cost limits: budget note near the step or time limit ===
    def _warn_budget(self, steps_left: int, wall_left: float, warned: set, warn_at: int):
        """Append a budget note to the last tool message (not sent yet, so the cached prefix
        is unchanged). Once when warn_at steps (a quarter of the budget, at most 10) or 3 minutes
        remain, and again at 2 steps."""
        key = None
        if steps_left <= 2 and "final" not in warned:
            key = "final"
        elif (steps_left <= warn_at or wall_left <= config.WARN_WALL_LEFT_S) \
                and "first" not in warned:
            key = "first"
        if key:
            warned.update({key, "first"})
            self.messages[-1]["content"] += "\n" + prompts.budget_note(steps_left, wall_left)
            self.trace.stat("budget_note", role=self.role, steps_left=steps_left, wall_left_s=int(wall_left))

    def resume(self, user_text: str, max_steps: int, wall_s: float) -> Result:
        """Continue the same history with a new instruction (e.g. after a failed evaluation)."""
        self.messages.append({"role": "user", "content": user_text})
        self.stalled = False
        return self.run(max_steps, wall_s)

    # ---- one tool call ---------------------------------------------------------------------

    def _handle(self, call, it) -> tuple:
        """Returns (observation, finished)."""
        if call.function.name != "bash":
            return f"Unknown tool {call.function.name!r}. The only tool is bash.", False
        try:
            args = json.loads(call.function.arguments or "{}")
            command = args["command"]
            if not isinstance(command, str) or not command.strip():
                raise ValueError("empty command")
        except (ValueError, KeyError, TypeError) as e:
            return (f"Could not parse the tool call arguments ({e}). "
                    'Call bash with JSON arguments like {"command": "ls"}.'), False

        if DONE_RE.match(command):
            self.trace.tool_call(it, "bash", {"command": command})
            if self.finish_gate:
                gate_msg = self.finish_gate(getattr(self, "reply_text", ""))
                if gate_msg:
                    self.trace.tool_result(it, "bash", gate_msg, False)
                    return gate_msg, False
            self.trace.tool_result(it, "bash", "Submitted.", False)
            return "Submitted.", True

        obs, r = self.shell.tool(it, self.role, command, args.get("timeout"), self.limits.get("output_limit"))
        if "TASK_DONE" in command:
            obs += "\n<note>To finish, call bash with exactly `echo TASK_DONE` on its own.</note>"

        key = (command.strip(), r.get("output"))
        self.repeats[key] += 1
        n = self.repeats[key]
        if n >= 2 * config.REPEAT_WARN:
            self.stalled = True
        elif n >= config.REPEAT_WARN:
            self.repeat_warned = True
            obs += (f"\n<warning>You have run this exact command with the same result {n} times. "
                    f"Change your approach.</warning>")
        return obs, False

    def _tokens(self) -> int:
        chars = 0
        for m in self.messages:
            chars += len(m.get("content") or "")
            for c in m.get("tool_calls") or []:
                chars += len(c["function"]["arguments"])
        return int(chars / config.CHARS_PER_TOKEN)

    def _compact_if_needed(self):
        """Replace old tool outputs with short stubs once the history is too long."""
        if self._tokens() >= self.limits.get("compact_at", config.COMPACT_AT_TOKENS):
            self.compact_to(0, config.COMPACT_KEEP_RECENT)

    def compact_to(self, target_tokens: int, keep_recent: int):
        """Stub old tool outputs, oldest first, until the history is under target_tokens (0: stub
        all but the last keep_recent). The task, the plan, the Expert's advice and the grading
        results are messages, not tool outputs, so they are never removed."""
        before = self._tokens()
        if target_tokens and before <= target_tokens:
            return
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool"]
        cleared = 0
        for i in (tool_idx[:-keep_recent] if keep_recent else tool_idx):
            if target_tokens and self._tokens() <= target_tokens:
                break
            m = self.messages[i]
            text = m.get("content") or ""
            if text.startswith("[old output") or len(text) <= config.COMPACT_KEEP_HEAD + 100:
                continue
            m["content"] = (f"[old output shortened to save context: {len(text)} characters; run the "
                            f"command again if you need it]\n{text[:config.COMPACT_KEEP_HEAD]}")
            cleared += 1
        if cleared:
            self.trace.stat("compact", role=self.role, tokens_before=before, tokens_after=self._tokens(),
                            cleared=cleared)

    def ask_tool(self, instruction: str, tool: dict, ack: str = "Received.") -> dict:
        """One reply in this same history where the only tool offered is `tool`; returns its
        arguments ({} if the model did not call it). A tool call is how this model reliably gives
        structured text mid-task (asked for plain text, it tends to write a tool call as text).
        Called between steps, after the tool results, so the history stays valid."""
        import openai
        name = tool["function"]["name"]
        self.messages.append({"role": "user", "content": instruction})
        try:
            msg, _f, it = self.llm.chat(self.tier, self.messages, self.trace, self.role, tools=[tool],
                                        max_tokens=self.limits["max_tokens"],
                                        temperature=self.limits.get("temperature"))
        except openai.BadRequestError as e:
            self.trace.stat("error", role=self.role, error=str(e)[:500])
            self.messages.pop()
            return {}
        calls = msg.tool_calls or []
        if not calls:
            self.messages.append({"role": "assistant", "content": (msg.content or "").strip() or "(no plan)"})
            return {}
        self.messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]})
        args = {}
        for c in calls:
            if c.function.name == name and not args:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except ValueError:
                    args = {}
                self.trace.tool_call(it, name, args)
                self.trace.tool_result(it, name, ack, False)
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": ack})
            else:
                self.messages.append({"role": "tool", "tool_call_id": c.id,
                                      "content": f"Not run: only {name} is available in this reply."})
        return args

    def ask_text(self, instruction: str, tier: str = None) -> str:
        """One reply with no tools offered, in this same history (e.g. the plan at the checkpoint).
        Called between steps, after the tool results, so the history stays valid."""
        import openai
        self.messages.append({"role": "user", "content": instruction})
        tier = tier or self.tier
        try:
            msg, _f, _it = self.llm.chat(tier, self.messages, self.trace, self.role,
                                         max_tokens=self.limits["max_tokens"],
                                         temperature=self.limits.get("temperature") if tier == self.tier else None)
        except openai.BadRequestError as e:
            self.trace.stat("error", role=self.role, error=str(e)[:500])
            self.messages.pop()
            return ""
        text = (msg.content or "").strip()
        self.messages.append({"role": "assistant", "content": text or "(no text)"})
        return text

    def _end(self, reason: str) -> Result:
        return self._with_summary(Result(reason, "", self.steps))

    def _with_summary(self, res: Result) -> Result:
        """The model often finishes with a bare tool call and keeps its prose in its hidden
        reasoning. Then one more call with no tools offered asks for the summary/report, so the
        model has to answer in text. The history is cached, so this call is cheap."""
        if res.summary or not self.closing or not self.state.may_call_model():
            return res
        import openai
        self.messages.append({"role": "user", "content": self.closing})
        try:
            msg, _finish, _it = self.llm.chat(self.tier, self.messages, self.trace, self.role,
                                              max_tokens=self.limits["max_tokens"],
                                              temperature=self.limits.get("temperature"))
        except openai.BadRequestError as e:
            self.trace.stat("error", role=self.role, error=str(e)[:500])
            self.messages.pop()
            return res
        text = (msg.content or "").strip()
        self.messages.append({"role": "assistant", "content": text})
        self.trace.stat("closing", role=self.role, exit_reason=res.exit_reason, chars=len(text))
        return Result(res.exit_reason, text[:4000], res.steps)
