"""The bash tool: every command goes to the task container through Sandbox.exec.

Each command runs in a fresh shell in the repository root (the sandbox server uses sh -c;
we run bash inside it when the image has bash). Output longer than OUTPUT_LIMIT is cut to
its head and tail for the model, and the full text is saved under /work, outside the repo,
so it never ends up in the patch.
"""

import itertools
import re
import shlex
import time

from . import config
from .sandbox import SandboxError, SandboxPathError

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the repository root. Each call is a fresh shell: "
                       "cd and exported variables do not carry over.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run."},
                "timeout": {"type": "integer",
                            "description": f"Seconds before the command is killed "
                                           f"(default {config.CMD_TIMEOUT_S}, max {config.CMD_TIMEOUT_MAX_S})."},
            },
            "required": ["command"],
        },
    },
}

# Keep pagers, progress bars and colour codes out of the output. Passed through `env`, not
# typed into the command, so bash's error messages quote only the model's own command.
ENV_VARS = ("PAGER=cat GIT_PAGER=cat MANPAGER=cat LESS=-R PIP_PROGRESS_BAR=off "
            "TQDM_DISABLE=1 NO_COLOR=1 TERM=dumb PYTHONDONTWRITEBYTECODE=1")


class Shell:
    """Bash for one task's sandbox."""

    _ids = itertools.count(1)

    def __init__(self, sb, trace, setup: str = "", forbid: str = ""):
        self.sb = sb
        self.trace = trace
        self.setup = setup     # shell code run before every command (e.g. a worktree's PYTHONPATH)
        self.forbid = forbid   # a path this shell's commands may not touch (another worker's repository)
        try:
            self.has_bash = sb.exec("command -v bash", timeout_s=30).get("exit_code") == 0
        except SandboxError:
            self.has_bash = False

    def run(self, command: str, timeout_s: int = None) -> dict:
        """Run without logging (harness bookkeeping). Returns the sandbox's dict, or one
        with exit_code -1 and the error when the sandbox cannot be reached."""
        timeout_s = max(1, min(int(timeout_s or config.CMD_TIMEOUT_S), config.CMD_TIMEOUT_MAX_S))
        shell = "bash" if self.has_bash else "sh"
        if self.setup:
            # the command goes through eval, so error messages still quote only the command itself
            full = (f"env {ENV_VARS} A3CMD={shlex.quote(command)} {shell} -c "
                    + shlex.quote(self.setup + '; eval "$A3CMD"'))
        else:
            full = f"env {ENV_VARS} {shell} -c {shlex.quote(command)}"
        try:
            return self.sb.exec(full, timeout_s=timeout_s)
        except (SandboxError, SandboxPathError) as e:
            return {"output": f"sandbox error: {e}", "exit_code": -1, "timed_out": False}

    def tool(self, iteration: int, role: str, command: str, timeout_s=None, output_limit=None) -> tuple:
        """Run a model-issued command, log it, and return (observation, result dict)."""
        args = {"command": command}
        if timeout_s:
            args["timeout"] = timeout_s
        self.trace.tool_call(iteration, "bash", args)
        if self.forbid and re.search(rf"(?<![\w.-]){re.escape(self.forbid)}(?=[/\s'\";)|]|$)", command):
            obs = (f"<refused>Not run: {self.forbid} belongs to another worker. Your copy of the "
                   f"repository is {self.sb.workdir}: use paths inside it (or relative paths; commands "
                   f"start there).</refused>")
            self.trace.tool_result(iteration, "bash", obs, True)
            return obs, {"output": obs, "exit_code": -2, "timed_out": False}
        t0 = time.time()
        r = self.run(command, timeout_s)
        took = time.time() - t0
        obs = self._observation(r, timeout_s, output_limit or config.OUTPUT_LIMIT)
        is_error = r.get("exit_code") != 0 or bool(r.get("timed_out"))
        self.trace.tool_result(iteration, "bash", obs, is_error)
        self.trace.stat("tool", iteration=iteration, role=role, seconds=round(took, 2),
                        exit_code=r.get("exit_code"), timed_out=r.get("timed_out"),
                        output_chars=len(r.get("output") or ""))
        return obs, r

    def _observation(self, r: dict, timeout_s, limit: int) -> str:
        out = r.get("output") or ""
        parts = []
        if r.get("timed_out"):
            parts.append(f"<timed_out>killed after {timeout_s or config.CMD_TIMEOUT_S} s</timed_out>")
        parts.append(f"<returncode>{r.get('exit_code')}</returncode>")
        if len(out) <= limit:
            parts.append(f"<output>\n{out}</output>")
            return "\n".join(parts)
        half = limit // 2
        saved = self._save_full(out)
        where = f"The full output is saved at {saved}; search it with grep, head or sed. " if saved else ""
        parts.append(
            f"<warning>The output was too long ({len(out)} characters). {where}"
            f"Prefer a command that prints less.</warning>\n"
            f"<output_head>\n{out[:half]}\n</output_head>\n"
            f"<elided_chars>{len(out) - 2 * half}</elided_chars>\n"
            f"<output_tail>\n{out[-half:]}\n</output_tail>")
        return "\n".join(parts)

    def _save_full(self, text: str):
        path = f"{config.FULL_OUTPUT_DIR}/out_{next(self._ids)}.txt"
        try:
            self.sb.write_text(path, text)
            return path
        except (SandboxError, SandboxPathError):
            return None
