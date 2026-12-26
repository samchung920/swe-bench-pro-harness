"""Scripted code context (no LLM), v9: the code the Expert would otherwise spend its first replies
finding and reading, put in its first prompt.

1. Names from the task text (survey.task_terms, plus "Name: X"-style lines of the interface).
2. Where each name is defined: definition lines found with `git grep -E` (Python def/class, Go
   func/type, JS/TS function/class/const/interface/type/enum and methods), non-test files first,
   at most CONTEXT_DEFS_PER_NAME per name -> a window of lines around each, with line numbers.
3. Files named in the task: an outline (their definition lines), or "does not exist yet".
4. The related test files (from test discovery): the lines around the first mentions of the names.
Capped at CONTEXT_PACK_CHARS, in that order of priority. Nothing here is task- or
repository-specific: it reads the task text and the repository's own files.
"""

import re
import shlex
import time

from . import config
from .checks import TEST_FILE_RE
from .survey import task_terms

_END = "([^A-Za-z0-9_]|$)"
_SKIP = ("node_modules/", "vendor/", "/dist/", "dist/", ".min.", "third_party/")
_INTERFACE_NAME = re.compile(r"(?im)^\s*[-*]?\s*(?:name|function|method|class|type|struct|interface)\s*:\s*`?"
                             r"([A-Za-z_][A-Za-z0-9_.]*)")
_OUTLINE_RE = (r"^[[:space:]]*((async[[:space:]]+)?def|class|func|type|interface|enum|function|"
               r"export[[:space:]]+(default[[:space:]]+)?(async[[:space:]]+)?(function|class|const|interface|type|enum))"
               r"[[:space:]]")


# FEATURE 2: generic definition patterns per language (how Python, Go and JS/TS define things;
# nothing specific to any repository)
def def_patterns(name: str) -> list:
    """Extended regexes for lines that define `name`, in the common languages."""
    n = re.escape(name)
    s = "[[:space:]]"
    mods = "((public|private|protected|static|async|readonly|override|get|set)" + s + "+)*"
    return [
        f"^{s}*(async{s}+)?def{s}+{n}{_END}",                       # Python
        f"^{s}*(export{s}+)?(default{s}+)?(abstract{s}+)?class{s}+{n}{_END}",   # Python, JS/TS, Java
        f"^func{s}+(\\([^)]*\\){s}*)?{n}{_END}",                     # Go function or method
        f"^type{s}+{n}{_END}",                                        # Go type, TS alias
        f"(function\\*?|interface|enum|type){s}+{n}{_END}",            # JS/TS
        f"(const|let|var){s}+{n}{s}*(=|:)",                          # JS/TS/Go variables
        f"^{s}*{mods}{n}{s}*\\([^;]*\\{{{s}*$",                        # JS/TS method opening a block
        f"^{n}{s}*=",                                                 # module-level assignment
    ]


def names_from_task(task: dict, limit: int = 10) -> list:
    idents, _ = task_terms(task)
    extra = [m.split(".")[-1] for m in _INTERFACE_NAME.findall(task.get("interface") or "")]
    out = []
    for n in extra + idents:
        if len(n) >= 3 and n not in out:
            out.append(n)
    return out[:limit]


def _skip(path: str) -> bool:
    return any(s in path for s in _SKIP)


def find_definitions(shell, name: str) -> list:
    """[(path, line)] where name is defined, non-test files first."""
    pats = " ".join(f"-e {shlex.quote(p)}" for p in def_patterns(name))
    out = shell.run(f"git grep -n -I -E {pats} -- . 2>/dev/null | head -60", timeout_s=60).get("output") or ""
    hits = []
    for line in out.splitlines():
        m = re.match(r"^(.+?):(\d+):", line)
        if m and not _skip(m.group(1)):
            hits.append((m.group(1), int(m.group(2))))
    hits.sort(key=lambda h: (bool(TEST_FILE_RE.search(h[0])), len(h[0])))
    return hits[:config.CONTEXT_DEFS_PER_NAME]


def _numbered(shell, path: str, start: int, end: int) -> str:
    cmd = f"awk 'NR>={start} && NR<={end} {{printf \"%d\\t%s\\n\", NR, $0}}' {shlex.quote(path)}"
    r = shell.run(cmd, timeout_s=30)
    if r.get("exit_code") != 0:          # e.g. no awk in the image, or the file is unreadable
        return ""
    return (r.get("output") or "")[:config.CONTEXT_WINDOW_CHARS]


def _merge(windows: list) -> list:
    """Merge overlapping (path, start, end) windows in the same file, keeping first-seen order."""
    out = []
    for path, a, b in windows:
        for i, (p, x, y) in enumerate(out):
            if p == path and a <= y + 1 and b >= x - 1:
                out[i] = (p, min(a, x), max(b, y))
                break
        else:
            out.append((path, a, b))
    return out


# === FEATURE 2: scripted exploration (3/3): code that defines the task's names ===
def build(shell, task: dict, test_files=()) -> tuple:
    """Returns (text, stats)."""
    # 1. names from the task text (as in the survey, plus 'Name: X' lines of the interface)
    names = names_from_task(task)
    _, paths = task_terms(task)
    before, after = config.CONTEXT_WINDOW
    windows, found = [], {}
    t0 = time.time()
    # 2. where each name is DEFINED (def_patterns), at most 2 places per name, source files before tests
    for name in names:
        if time.time() - t0 > config.CONTEXT_MAX_S:      # a huge repository: stop looking
            break
        hits = find_definitions(shell, name)
        found[name] = len(hits)
        windows += [(p, max(1, ln - before), ln + after) for p, ln in hits]
    parts, used = [], 0

    def add(text: str) -> bool:
        nonlocal used
        if used + len(text) > config.CONTEXT_PACK_CHARS:
            return False
        parts.append(text)
        used += len(text)
        return True

    # 3. paste ~45 lines around each definition, with line numbers
    n_defs = 0
    for path, a, b in _merge(windows):
        body = _numbered(shell, path, a, b)
        if body.strip() and add(f"### {path} (lines {a}-{b})\n{body.rstrip()}\n"):
            n_defs += 1
    # 4. files the task names: an outline of their definitions, or 'does not exist yet'
    for p in paths:
        if any(w[0] == p for w in windows):
            continue
        if shell.run(f"[ -f {shlex.quote(p)} ]", timeout_s=30).get("exit_code") != 0:
            add(f"### {p}: does not exist yet\n")
            continue
        outline = shell.run(f"grep -n -E {shlex.quote(_OUTLINE_RE)} {shlex.quote(p)} | head -60",
                            timeout_s=30).get("output") or ""
        if outline.strip():
            add(f"### {p} (outline: definition lines)\n{outline.rstrip()}\n")
    # 5. where the related tests mention those names (~25 lines each); all of it capped at 40,000 characters
    tests_shown = 0
    words = " ".join(f"-e {shlex.quote(n)}" for n in names)
    for tf in list(test_files)[:2]:
        if not names:
            break
        shown = []
        out = shell.run(f"grep -n -w -F {words} {shlex.quote(tf)} | head -2", timeout_s=30).get("output") or ""
        for line in out.splitlines():
            m = re.match(r"^(\d+):", line)
            if not m:
                continue
            ln = int(m.group(1))
            if any(a <= ln <= b for a, b in shown):
                continue
            shown.append((max(1, ln - 12), ln + 12))
            body = _numbered(shell, tf, max(1, ln - 12), ln + 12)
            if body.strip() and add(f"### {tf} (lines {max(1, ln - 12)}-{ln + 12}, related test)\n{body.rstrip()}\n"):
                tests_shown += 1
    stats = {"names": len(names), "names_defined": sum(1 for v in found.values() if v),
             "snippets": n_defs, "test_snippets": tests_shown, "chars": used}
    return "\n".join(parts), stats
