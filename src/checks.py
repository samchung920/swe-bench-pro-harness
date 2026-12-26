"""Scripted pre-submit checks (no LLM), run when the worker finishes and before any grading.

- Edits to existing test files are undone: the hidden tests bring their own versions, and the
  worker was told not to touch them. New files are left alone (a fix may add one).
- Changed files must at least compile: py_compile for Python, `go build` for the changed Go
  packages, `node --check` for plain JavaScript. A patch that does not build fails every
  hidden test, and a grading spent on it costs minutes.
The language is picked from the changed files' extensions; nothing here is repository-specific.
"""

import os
import re
import shlex

TEST_FILE_RE = re.compile(
    r"(^|/)(tests?|__tests__)/"                 # files under a test directory
    r"|(^|/)test_[^/]*\.py$|_test\.(py|go)$"    # Python / Go test files
    r"|\.(test|spec)\.[cm]?[jt]sx?$")           # JS / TS test files


def changed(shell) -> list:
    """[(status, path)] from git status (including untracked files), or [] if git fails."""
    r = shell.run("git status --porcelain --untracked-files=all", timeout_s=60)
    if r.get("exit_code") != 0:
        return []
    out = []
    for line in (r.get("output") or "").splitlines():
        if len(line) < 4:
            continue
        status, path = line[:2], line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        out.append((status, path.strip().strip('"')))
    return out


ARTIFACT_RE = re.compile(r"(^|/)(__pycache__|\.pytest_cache|\.mypy_cache)/|\.(pyc|pyo|class|o)$")


def remove_artifacts(shell, files: list = None) -> list:
    """Delete untracked build artifacts (bytecode, caches, object files): `git add -N .` would put
    them into the patch, and a binary file can make the whole patch fail to apply."""
    files = changed(shell) if files is None else files
    junk = [p for st, p in files if st == "??" and ARTIFACT_RE.search(p)]
    if junk:
        shell.run("rm -rf -- " + " ".join(shlex.quote(p) for p in junk), timeout_s=60)
    return junk


def revert_test_edits(shell, files: list) -> list:
    """Undo changes to tracked test files. Returns the paths reverted."""
    targets = [p for st, p in files if st != "??" and TEST_FILE_RE.search(p)]
    if targets:
        shell.run("git checkout -q -- " + " ".join(shlex.quote(p) for p in targets), timeout_s=60)
    return targets


def build_problems(shell, files: list) -> list:
    """Compile/syntax errors in the changed files, as short messages (empty if none)."""
    present = [p for st, p in files if "D" not in st]
    problems = []

    py = [p for p in present if p.endswith(".py")]
    if py:
        cmd = ('PY=$(command -v python3 || command -v python) || exit 0; '
               '"$PY" -m py_compile ' + " ".join(shlex.quote(p) for p in py))
        r = shell.run(cmd, timeout_s=120)
        if _failed(r):
            problems.append("Python syntax check failed:\n" + _tail(r))

    go_dirs = sorted({os.path.dirname(p) or "." for p in present if p.endswith(".go")
                      and not p.endswith("_test.go")})
    if go_dirs:
        pkgs = " ".join(shlex.quote("./" + d if d != "." else ".") for d in go_dirs)
        # -o into /tmp: building a single main package would otherwise write a binary into the repo
        r = shell.run(f"[ -f go.mod ] || exit 0; command -v go >/dev/null || exit 0; "
                      f"mkdir -p /tmp/a3_gobuild && go build -o /tmp/a3_gobuild/ {pkgs}", timeout_s=600)
        if _failed(r):
            problems.append("`go build` of the changed packages failed:\n" + _tail(r))

    js = [p for p in present if re.search(r"\.[cm]?js$", p)]
    if js:
        cmd = ("command -v node >/dev/null || exit 0; rc=0; for f in "
               + " ".join(shlex.quote(p) for p in js)
               + '; do node --check "$f" || rc=1; done; exit $rc')
        r = shell.run(cmd, timeout_s=120)
        if _failed(r):
            problems.append("JavaScript syntax check failed:\n" + _tail(r))
    return problems


def _failed(r: dict) -> bool:
    """A real failure. A timeout or an unreachable sandbox (-1) is not evidence against the
    patch, so it does not block the worker."""
    return not r.get("timed_out") and r.get("exit_code") not in (0, None, -1)


def _tail(r: dict, n: int = 2500) -> str:
    return (r.get("output") or "").strip()[-n:]
