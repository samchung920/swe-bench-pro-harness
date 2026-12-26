"""Scripted repository survey (no LLM): replaces the LLM scouts in v2.

Two shell commands in the task container, a few seconds in all:
  1. layout: top-level entries, project/config files, test directories, the test script in
     package.json if there is one;
  2. where the task's names live: identifiers and file paths taken from the interface,
     requirements and problem statement, each looked up with `git grep -l -w`.
Everything here is generic: it reads the project's own files and the task text.
"""

import re
import shlex

from . import config

# FEATURE 2: the layout script, the same for every repository: top-level entries, standard project
# files, test folders, package.json scripts
LAYOUT_SH = r"""
echo "## top level"; ls -1A | grep -v '^\.git$' | head -40
echo "## project files"
for f in pyproject.toml setup.py setup.cfg pytest.ini tox.ini conftest.py requirements.txt Pipfile \
         go.mod package.json tsconfig.json jest.config.js jest.config.ts vitest.config.ts karma.conf.js \
         Cargo.toml pom.xml build.gradle Gemfile Makefile; do [ -e "$f" ] && echo "$f"; done
echo "## test directories"
find . -maxdepth 4 -type d \( -name test -o -name tests -o -name __tests__ -o -name spec \) \
     -not -path './node_modules/*' -not -path './.git/*' 2>/dev/null | head -15
if [ -f package.json ]; then
  echo "## package.json scripts"
  sed -n '/"scripts"[[:space:]]*:/,/}/p' package.json | head -25
fi
"""

_STOP = {"None", "True", "False", "self", "this", "null", "true", "false", "return", "string", "number",
         "boolean", "object", "function", "class", "const", "async", "await", "import", "export"}
_CODE_SPAN = re.compile(r"`([^`\n]{3,80})`")
_IDENT = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\b")
_PATH = re.compile(r"\b([\w.-]+(?:/[\w.-]+)+\.[A-Za-z]{1,5})\b")


def _distinctive(name: str) -> bool:
    """Worth grepping: has an underscore, an inner capital (camelCase / CamelCase) or a dot."""
    base = name.split(".")[-1]
    return (len(base) >= 4 and base not in _STOP
            and ("_" in base or re.search(r"[a-z][A-Z]", base) or "." in name))


# FEATURE 2: names worth searching for (an underscore, an inner capital or a dot) and file paths,
# taken from the interface, requirements and problem statement, in that order
def task_terms(task: dict, limit: int = 12) -> tuple:
    """(identifiers, paths) from the task text, interface first."""
    idents, paths = [], []
    for field in ("interface", "requirements", "problem_statement"):
        text = task.get(field) or ""
        for p in _PATH.findall(text):
            if p not in paths:
                paths.append(p)
        spans = _CODE_SPAN.findall(text)
        for chunk in spans + [text]:
            for name in _IDENT.findall(chunk):
                base = name.split(".")[-1]
                if _distinctive(name) and base not in idents and not re.search(r"\.[A-Za-z]{1,5}$", name):
                    idents.append(base)
    return idents[:limit], paths[:8]


# === FEATURE 2: scripted exploration (1/3): repository map, no model ===
def survey(shell, task: dict) -> str:
    # 1. run the layout script in the task's container
    layout = shell.run(LAYOUT_SH, timeout_s=60).get("output") or ""
    # 2. code names and file paths from the task text (the same text the Expert gets)
    idents, paths = task_terms(task)
    parts = [layout.strip()]
    # 3. which of the named paths exist
    if paths:
        cmd = "; ".join(f"[ -e {shlex.quote(p)} ] && echo {shlex.quote('exists: ' + p)}" for p in paths)
        out = (shell.run(cmd + "; true", timeout_s=30).get("output") or "").strip()
        if out:
            parts.append("## paths named in the task\n" + out)
    # 4. which files mention each name (git grep: whole words, tracked files only, 6 per name)
    if idents:
        loop = "; ".join(
            f"echo {shlex.quote('### ' + t)}; git grep -l -w -F -e {shlex.quote(t)} -- . 2>/dev/null | head -6"
            for t in idents)
        out = (shell.run(loop, timeout_s=90).get("output") or "").strip()
        if out:
            parts.append("## files mentioning names from the task (git grep -w)\n" + out)
    # 5. join and cap at 3,000 characters: this becomes the <survey> section of the Expert's prompt
    text = "\n\n".join(p for p in parts if p)
    if len(text) > config.SURVEY_CHARS:
        text = text[:config.SURVEY_CHARS] + "\n... [survey cut]"
    return text
