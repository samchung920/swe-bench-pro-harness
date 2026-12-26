"""Scripted test discovery (no LLM): find and confirm a command that runs the tests related to the
task, before the worker starts. This is what v1's test scout contributed (a command that works and
the current result), without the 20 LLM steps.

1. Related test files: test files that mention names from the task (git grep -w), up to 3.
2. Runner, from the project's own setup: pytest for Python, `go test` on the test files'
   packages, jest/vitest from node_modules/.bin for JavaScript/TypeScript. Nothing else is guessed.
3. Run it once with a timeout and keep the exit code, the time it took and the tail of the output.
Nothing here is repository-specific: the language and runner come from the files themselves.
"""

import os
import shlex
import time
from dataclasses import dataclass

from . import config
from .checks import TEST_FILE_RE
from .survey import task_terms


@dataclass
class TestInfo:
    command: str = ""        # empty when no runner could be found
    files: tuple = ()
    exit_code: int = None
    seconds: float = 0.0
    tail: str = ""
    note: str = ""           # why there is no command, or that it timed out

    @property
    def usable(self) -> bool:
        """Fast and runnable enough to rerun after edits."""
        return bool(self.command) and not self.note and self.seconds <= config.AUTO_TEST_IF_BASELINE_UNDER_S

    def describe(self) -> str:
        if not self.command:
            return self.note or "No related tests were found automatically."
        status = (f"exit code {self.exit_code} after {self.seconds:.0f} s" if not self.note else self.note)
        return (f"Command: {self.command}\nIt was run once before any change ({status}). End of its output:\n"
                f"{self.tail}")


def _related_test_files(shell, task) -> list:
    idents, _ = task_terms(task)
    if not idents:
        return []
    loop = "; ".join(f"git grep -l -w -F -e {shlex.quote(t)} -- . 2>/dev/null | head -60" for t in idents)
    out = shell.run(loop, timeout_s=90).get("output") or ""
    counts = {}
    for f in out.split():
        if TEST_FILE_RE.search(f) and "/node_modules/" not in f:
            counts[f] = counts.get(f, 0) + 1
    return sorted(counts, key=lambda f: (-counts[f], len(f)))[:3]


def _command(shell, files: list) -> str:
    py = [f for f in files if f.endswith(".py")]
    go = sorted({os.path.dirname(f) or "." for f in files if f.endswith("_test.go")})
    js = [f for f in files if f.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"))]
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)   # noqa: E731
    if py:
        r = shell.run('PY=$(command -v python3 || command -v python) && "$PY" -m pytest --version', timeout_s=60)
        if r.get("exit_code") == 0:
            pybin = "python3" if shell.run("command -v python3", timeout_s=30).get("exit_code") == 0 else "python"
            return f"{pybin} -m pytest -x -q -p no:cacheprovider {q(py)}"
    if go and shell.run("[ -f go.mod ] && command -v go", timeout_s=30).get("exit_code") == 0:
        return "go test " + q(["./" + d if d != "." else "." for d in go[:2]])
    if js:
        for runner, args in (("jest", "--ci"), ("vitest", "run")):
            if shell.run(f"[ -x node_modules/.bin/{runner} ]", timeout_s=30).get("exit_code") == 0:
                return f"node_modules/.bin/{runner} {args} {q(js)}"
    return ""


def _wrapped(cmd: str) -> str:
    """Keep the runner's exit code (a pipe into tail would report tail's) and only the output's end."""
    # a temp file per run: two workers in one container may run tests at the same time
    return (f'f=$(mktemp /tmp/a3_tests.XXXXXX); {{ {cmd} ; }} > "$f" 2>&1; rc=$?; tail -n 40 "$f"; '
            f'rm -f "$f"; exit $rc')


# === FEATURE 2: scripted exploration (2/3): related-test command, confirmed by running it ===
def find_tests(shell, task) -> TestInfo:
    # 1. up to 3 existing test files that mention names from the task
    files = _related_test_files(shell, task)
    if not files:
        return TestInfo(note="No test files mentioning names from the task were found.")
    # 2. how this repository runs them: pytest, go test, or the project's own jest/vitest
    cmd = _command(shell, files)
    if not cmd:
        return TestInfo(files=tuple(files), note="Related test files: " + ", ".join(files)
                        + ". No runner was detected automatically; find out how this project runs them.")
    # 3. run the command once, before any change: the Expert gets a command known to work
    t0 = time.time()
    r = shell.run(_wrapped(cmd), timeout_s=config.TESTFIND_TIMEOUT_S)
    took = time.time() - t0
    # 4. record exit code, time and the end of the output; the auto-test reruns this command after edits
    info = TestInfo(command=cmd, files=tuple(files), exit_code=r.get("exit_code"), seconds=took,
                    tail=(r.get("output") or "").strip()[-config.TEST_TAIL_CHARS:])
    if r.get("timed_out"):
        info.note = f"it timed out after {config.TESTFIND_TIMEOUT_S} s: too slow to rerun after every edit"
    return info


def run_tests(shell, info: TestInfo) -> str:
    """Rerun the confirmed command (after an edit). Returns a short result for the history."""
    t0 = time.time()
    r = shell.run(_wrapped(info.command), timeout_s=config.AUTO_TEST_TIMEOUT_S)
    tail = (r.get("output") or "").strip()[-config.TEST_TAIL_CHARS:]
    timed = " (timed out)" if r.get("timed_out") else ""
    return f"{info.command}\n(exit code {r.get('exit_code')}{timed}, {time.time() - t0:.0f} s)\n{tail}"


def run_check(shell, command: str, timeout_s: int) -> tuple:
    """Run a check (e.g. a worker's reproduction script). Returns (passed, exit_code, tail)."""
    r = shell.run(_wrapped(command), timeout_s=timeout_s)
    code = r.get("exit_code")
    passed = code == 0 and not r.get("timed_out")
    tail = (r.get("output") or "").strip()[-config.TEST_TAIL_CHARS:]
    if r.get("timed_out"):
        tail += f"\n(timed out after {timeout_s} s)"
    return passed, code, tail
