"""Prompts. General instructions only: nothing about any benchmark task, repository or
failure seen in local runs (course rule). Record every edit, with its general reason, in
PROMPT_CHANGELOG.md.

The worker prompt is adapted from mini-swe-agent's SWE-bench config
(SWE-agent/mini-swe-agent, src/minisweagent/config/benchmarks/swebench.yaml, MIT).
"""

FINISH = """When you are done, write your {what} and, in the same reply, call bash with exactly:
echo TASK_DONE
You cannot keep working after that."""


def _section(tag: str, text: str) -> str:
    text = (text or "").strip()
    return f"<{tag}>\n{text}\n</{tag}>\n\n" if text else ""


def _task_sections(task: dict) -> str:
    return (_section("task", task.get("problem_statement"))
            + _section("requirements", task.get("requirements"))
            + _section("interface", task.get("interface")))


def _workdir(task: dict) -> str:
    return task.get("workdir") or "the repository root"


def budget_note(steps_left: int, wall_left_s: float) -> str:
    """Appended to a tool result when an agent nears its step or time limit."""
    minutes = max(int(wall_left_s // 60), 0)
    return (f"<budget>You have at most {steps_left} replies and about {minutes} minutes left. Wrap "
            "up now: finish the change, run the most relevant check, then write your summary or "
            "report and call echo TASK_DONE. Work left unfinished at the limit is submitted as it "
            "is.</budget>")


SCOUT_CLOSING = ("Stop exploring. Write your report now as plain text, with the headings from the "
                 "instructions, at most 300 words. Do not call any tool.")
WORKER_CLOSING = ("Stop working. Write your summary now as plain text, at most 120 words: files changed, "
                  "what changed, which tests you ran and their results, and anything unfinished or "
                  "uncertain. Do not call any tool.")


# ---- scouts (read-only) --------------------------------------------------------------------

SCOUT_SYSTEM = (
    "You are a scout exploring a code repository through a Linux shell. You report what you "
    "find; you never change the repository. Be brief: short reasoning, then commands."
)

_SCOUT_RULES = """Rules
- Do not modify, create or delete any file in the repository. You may write in /tmp.
- Make several bash calls in one reply when they are independent (reading files, searches).
- Prefer narrow commands: grep -n, find, sed -n 'X,Yp', head. Each command runs in a fresh
  shell in {workdir}.
- You have at most {steps} replies, so stop exploring once you can write the report."""


def code_scout_task(task: dict, steps: int) -> str:
    return _task_sections(task) + f"""<instructions>
Find the code that a change resolving this task will need to modify or stay consistent with.
Do not try to solve the task.

{_SCOUT_RULES.format(workdir=_workdir(task), steps=steps)}

Report: at most 300 words, with these headings:
FILES: the files to change, with the functions or classes involved and their line numbers
RELATED: other code the change must stay consistent with (callers, similar implementations,
  registrations, exports)
CONVENTIONS: patterns of the surrounding code the change should follow
OPEN QUESTIONS: anything you could not settle

{FINISH.format(what="report")}
</instructions>"""


def test_scout_task(task: dict, steps: int) -> str:
    return _task_sections(task) + f"""<instructions>
Find out how to test a change for this task in this environment. Do not try to solve the task.
1. Identify the language, the test framework and how its tests are run here.
2. Find the existing test files that cover the code this task involves.
3. Run a narrow selection of those tests once (set a timeout) and note the results and the
   time it took.

{_SCOUT_RULES.format(workdir=_workdir(task), steps=steps)}

Report: at most 300 words, with these headings:
FRAMEWORK: language, test framework, how tests are invoked
COMMAND: one command that runs the relevant tests, confirmed to work here
RESULTS: what that command reports now, before any change (counts, failures)
RELATED TESTS: test files and functions that exercise the code involved
SETUP: anything needed to run tests (environment variables, build steps), or "none"

{FINISH.format(what="report")}
</instructions>"""


# ---- worker (Standard) ---------------------------------------------------------------------

WORKER_SYSTEM = (
    "You are a software engineer working on a code repository through a Linux shell. "
    "You solve the task by running bash commands. Keep your reasoning brief; let the commands "
    "and their output do the work."
)

# v9: the same, plus batching: several bash calls in one reply run in order and cost one reply.
# === FEATURE 3: cheap steps (3/3): batching: the prompt asks for 3-6 bash calls per reply while exploring ===
SOLO_SYSTEM = WORKER_SYSTEM + (
    " A reply can contain several bash calls; they run in order and count as one reply. While "
    "exploring, make 3-6 independent calls per reply (reads, searches, listings). Combine related "
    "checks into one command (cmd1; cmd2), and once the change is clear, make all of its edits in "
    "one reply."
)


APPROACHES = {
    "tests": "Start from the tests: write your reproduction check first, then find the code that "
             "makes it fail.",
    "code": "Start from the code: find and read the code path the task touches, then write your "
            "reproduction check and make the change.",
    "specs": "Start from the requirements and the interface: write down precisely what must change "
             "(names, signatures, behaviour, edge cases), then write your reproduction check from "
             "that list and make the change.",
}


def repro_instructions(path: str) -> str:
    return (f"Before changing any code, write a reproduction check at {path}: a bash script that runs "
            "from the repository root, uses only paths relative to it, and exits 0 only when the "
            "behaviour the task asks for is present (check each requirement and interface item; it "
            "may call python, go test, node, etc.). Run it once: it should fail now. After each of "
            "your edits the harness reruns it together with the related tests and shows you both "
            "results. It is also used to judge your change, so make it honest and specific.")


def worker_task(task: dict, survey: str = "", tests: str = "",
                code_report: str = "", test_report: str = "", own_copy_of: str = "",
                approach: str = "", repro_path: str = "", dossier: str = "", steps: int = 0,
                context: str = "") -> str:
    """own_copy_of: set for a worker in a separate copy of the repository (task["workdir"] is that
    copy); the original path must not be touched. approach / repro_path: v7's starting approach and
    reproduction check. dossier: v7's Expert stage (the workers' candidates and their results).
    steps: v9's reply budget, stated up front so the agent plans for it. context: v9's scripted code
    context (src/context.py)."""
    workdir = _workdir(task)
    scouting = ""
    if own_copy_of:
        scouting += (f"You work in your own copy of the repository at {workdir}. Use paths inside "
                     f"{workdir} only: never read or modify {own_copy_of}, which belongs to someone "
                     f"else. Commands already start in {workdir}, so relative paths are simplest.\n\n")
    if survey:
        scouting += ("A script surveyed the repository (layout, project files, and files that mention "
                     "names from the task):\n\n" + _section("survey", survey))
    if tests:
        scouting += ("The script also looked for the tests related to this task. Use this command to "
                     "check your work (after you edit files, the harness also reruns it and shows you "
                     "the result):\n\n" + _section("related_tests", tests))
    if code_report or test_report:
        scouting += ("Two scouts explored the repository before you. Their reports can be wrong or "
                     "incomplete: check them against the code.\n\n"
                     + _section("code_report", code_report) + _section("test_report", test_report))
    if context:
        scouting += ("A script collected code for you: where the names in the task are defined, an "
                     "outline of the files the task names, and the related tests' mentions of those "
                     "names (with line numbers). It may be incomplete or include code that does not "
                     "matter: read more where you need to, but do not re-read what is shown here.\n\n"
                     + _section("code_context", context))
    if repro_path:
        scouting += _section("reproduction_check", repro_instructions(repro_path))
    if approach in APPROACHES:
        scouting += _section("approach", APPROACHES[approach])
    planning = ""
    if dossier:
        planning = ("Other engineers worked on this task independently and their changes were graded "
                    "against the hidden tests; none passed. Their candidate patches are saved as files "
                    "(paths below) and the repository has been reset to the original code. Use what "
                    "they learned: improve the closest candidate (git apply it, then fix what is "
                    "missing) or write a better change, borrowing what was right.\n\n"
                    + _section("previous_attempts", dossier))
    if steps:
        # === FEATURE 4: time and cost limits: the reply budget stated up front ===
        planning += _section("budget", (
            f"You have at most {steps} replies, so work efficiently: put independent reads and "
            "searches in one reply as several bash calls (3-6 while exploring), read only the parts "
            "of files you need, "
            "do not re-read what you have already seen, and edit as soon as you know the change. "
            "Aim to have the change in place by about halfway through your budget, so the rest is "
            "left for testing and fixing it."))
    return (
        _task_sections(task) + scouting + planning
        + f"""<instructions>
Change non-test files in the repository at {workdir} so that the task is resolved: the
requirements are met and anything in the interface section exists exactly as specified
(names, signatures, locations). Hidden tests will check the behaviour described above.

Workflow
1. Find and read the relevant code. When you need several independent things (files to
   read, searches), make several bash calls in one reply.
2. Check the current behaviour with a small script in /tmp.
3. Edit the source code, following the conventions of the surrounding code.
4. Re-run your script. Then run the existing tests closest to the code you changed and fix
   anything you broke.
5. Before finishing, check every requirement and every interface item one by one with a quick
   script in /tmp (or an existing test), including the edge cases the task describes. Existing
   tests that pass do not show that new behaviour is there.

Rules
- Do not add or change test files. Put every script, note or log you write in /tmp.
  Every changed or new file in the repository becomes part of your submission.
- There is no internet access. If the task needs a new dependency, add it with the
  project's own package manager (it can install from local caches); never hand-edit lock
  or checksum files.
- Each command runs in a fresh shell in {workdir}: cd and exported variables do not carry
  over. Use non-interactive commands only (no editors, pagers or prompts).
- Edit files with sed, python, or a here-document (cat <<'EOF' > file).

Finishing
When the change is complete and the tests you ran pass, write a summary of at most 120
words (files changed, what changed, which tests you ran and their results, anything you
are unsure about) and, in the same reply, call bash with exactly:
echo TASK_DONE
You cannot keep working after that.
</instructions>"""
    )


def check_failed(problems: list, reverted: list) -> str:
    note = ""
    if reverted:
        note = ("Your edits to these existing test files were undone (the hidden tests bring their "
                "own versions): " + ", ".join(reverted) + "\n\n")
    return (note + "Your change does not pass the pre-submit checks, and a change that does not "
            "build fails every hidden test:\n\n" + "\n\n".join(problems)
            + "\n\nFix these, then call echo TASK_DONE again.")


def tests_reverted(reverted: list) -> str:
    return ("Your edits to these existing test files were undone (the hidden tests bring their own "
            "versions): " + ", ".join(reverted) + ". Check that your change still works without "
            "them, then call echo TASK_DONE again.")


def continue_after_eval(ev) -> str:
    """Sent to the same worker after its submission failed grading."""
    if ev is None:
        graded = "You finished without changing any file in the repository, so nothing was graded."
    else:
        graded = (f"Your submission was graded: {ev['tests_failed']} of {ev['tests_total']} hidden "
                  "tests failed.")
    return (
        f"{graded} The hidden tests check the behaviour described in the task, requirements and "
        "interface, and may include existing tests that must keep passing. Go through those "
        "sections point by point and compare each with your change: look for missing cases, "
        "different names or signatures, and behaviour you changed by accident. Fix what you find, "
        "re-run the related tests, and finish as before (summary, then echo TASK_DONE)."
    )


def finish_gate(status_lines: list) -> str:
    """Sent back the first time the worker finishes, so it sees exactly what it submits."""
    if not status_lines:
        return ("You have not changed any file in the repository, so there is nothing to submit. "
                "Make the change first. To give up anyway, call echo TASK_DONE again.")
    listing = "\n".join(status_lines[:60])
    more = f"\n... and {len(status_lines) - 60} more" if len(status_lines) > 60 else ""
    return (
        "Before you submit: the submission is built from every changed and new file in the "
        f"repository. `git status --porcelain` shows:\n{listing}{more}\n\n"
        "Remove anything that is not part of the fix (scratch scripts, logs, build output, test "
        "files you added), then call echo TASK_DONE again. If every file belongs to the fix, "
        "call echo TASK_DONE again now."
    )


# ---- expert (one call, no tools) -----------------------------------------------------------

EXPERT_SYSTEM = (
    "You are a senior software engineer reviewing a failed attempt to resolve a task in a code "
    "repository. You cannot run commands: you see the task, two scout reports, the attempt's "
    "changes and its grading results. Be specific and brief."
)


def expert_review(task: dict, code_report: str, test_report: str, attempts: list, diff: str) -> str:
    """attempts: [{"n", "exit_reason", "ev", "summary"}]."""
    lines = []
    for a in attempts:
        ev = a["ev"]
        graded = ("no change was submitted" if ev is None
                  else f"{ev['tests_failed']} of {ev['tests_total']} hidden tests failed")
        lines.append(f"Attempt {a['n']}: the worker stopped by {a['exit_reason']}; {graded}.\n"
                     f"Worker summary: {a['summary'] or '(none)'}")
    return (
        _task_sections(task)
        + _section("code_report", code_report) + _section("test_report", test_report)
        + _section("attempts", "\n\n".join(lines))
        + _section("current_diff", diff or "(no changes)")
        + """The hidden tests check the behaviour described in the task, requirements and interface,
and may include existing tests that must keep passing.

Reply in exactly this format:
DIAGNOSIS: what is most likely wrong or missing (at most 120 words)
DECISION: KEEP (the next attempt builds on the current changes) or RESET (it starts again from
the original code)
PLAN: numbered steps for the next attempt, naming the files and functions involved (at most
250 words)"""
    )


# ---- v5: information passed between the worker, the harness and the Expert ------------------

PLAN_CHECKPOINT = (
    "<checkpoint>Pause and write down your plan now by calling submit_plan (the only tool in this "
    "reply). Be concrete; at most 200 words in all. A senior engineer will read it and reply before "
    "you continue.</checkpoint>"
)

PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "Write down your plan before continuing.",
        "parameters": {
            "type": "object",
            "properties": {
                "files": {"type": "string", "description": "The files and functions you will change or create."},
                "change": {"type": "string", "description": "What you will change in each, concretely."},
                "verify": {"type": "string", "description": "How you will check each requirement and interface item (commands)."},
                "open": {"type": "string", "description": "What you are unsure about."},
            },
            "required": ["files", "change", "verify"],
        },
    },
}


def plan_text(args: dict) -> str:
    return "\n".join(f"{k.upper()}: {str(args.get(k, '')).strip()}" for k in ("files", "change", "verify", "open")
                     if str(args.get(k, "")).strip())

HANDBACK = ("<handover>The senior engineer hands the keyboard back. Continue from here: the history "
            "above shows what they did and why.</handover>")


def takeover(reason: str) -> str:
    return (f"<handover>The engineer seems stuck ({reason}). A senior engineer takes over for the next "
            "few replies, with the whole history above. Diagnose what is going wrong, then make "
            "concrete progress: fix the code, run the tests.</handover>")


def plan_feedback(text: str) -> str:
    return ("<expert_plan_review>A senior engineer read your plan:\n" + (text or "(no comment)")
            + "\nContinue the work (make a tool call).</expert_plan_review>")


def review_revise(points: str) -> str:
    return ("A senior engineer reviewed your change against the task, requirements and interface "
            "before submission and found gaps:\n\n" + points + "\n\nCheck each point against the "
            "code. Fix the ones that are real, re-run the related tests, then call echo TASK_DONE "
            "again with an updated summary.")


def graded_continue(ev) -> str:
    result = ("it contained no change" if ev is None
              else f"{ev['tests_failed']} of {ev['tests_total']} hidden tests failed")
    return (f"<graded>Your submission was graded: {result}. The hidden tests check the behaviour "
            "described in the task, requirements and interface, and may include existing tests that "
            "must keep passing. A senior engineer takes over for the next replies, with the whole "
            "history above: find what is wrong or missing, fix it, re-run the tests, and finish as "
            "before (summary, then echo TASK_DONE).</graded>")


EXPERT_PLAN_SYSTEM = (
    "You are a senior software engineer checking a junior engineer's plan before they edit code. "
    "You cannot run commands: you see the task, a survey of the repository, the related tests, "
    "their plan and their changes so far. Be brief and concrete."
)

EXPERT_REVIEW_SYSTEM = (
    "You are a senior software engineer reviewing a change before it is submitted. You cannot run "
    "commands: you see the task, a survey of the repository, the related tests and their latest "
    "result, the engineer's summary and the diff. Hidden tests will check the behaviour the task "
    "describes. Approve unless something the task asks for is missing or wrong; do not ask for "
    "style changes, extra tests or refactors."
)


def expert_plan_check(task: dict, survey: str, tests: str, plan: str, diff: str) -> str:
    return (
        _task_sections(task) + _section("survey", survey) + _section("related_tests", tests)
        + _section("plan", plan or "(no plan written)") + _section("changes_so_far", diff or "(none yet)")
        + """Check the plan against the requirements and the interface point by point: right files and
functions, nothing missing, nothing that would break existing behaviour, a sensible way to verify.
In at most 120 words: if the plan is sound, say "OK" and add only what would help; otherwise say
what is wrong or missing and what to do instead."""
    )


def expert_review(task: dict, survey: str, tests: str, last_test: str, diff: str, summary: str) -> str:
    return (
        _task_sections(task) + _section("survey", survey) + _section("related_tests", tests)
        + _section("latest_test_result", last_test or "(not run)")
        + _section("engineer_summary", summary or "(none)") + _section("diff", diff or "(no changes)")
        + """Go through the requirements and the interface point by point and check each against the
diff: names, signatures, file locations, behaviour, edge cases the task mentions, and existing
behaviour the change may break.

Reply in exactly this format:
VERDICT: APPROVE or REVISE
POINTS: if REVISE, a numbered list of what is missing or wrong, each naming the file and function
(at most 150 words); if APPROVE, the word none."""
    )
