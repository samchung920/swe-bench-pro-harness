"""One task from open to done(), run in its own thread.

v9 (config.MODE = "solo"): script scout + scripted code context (src/context.py) -> the Expert alone
in /app, one history (auto-test after edits, finish gate) -> grade -> only if close: the same history continues with the result for a few
steps -> grade (a worse second result puts the first patch back) -> done(k). See _solo.

v7/v8 (config.MODE = "workers"):

    0. script scout   survey + test discovery (a related-test command, confirmed by running it)
    1. workers        up to MAX_WORKERS Standard workers in parallel, each one history, its own copy
                      of the repository (worker 1: /app; others: full copies, verified by a baseline
                      test run) and its own starting approach. Each writes a reproduction check
                      (REPRO_DIR<n>/run.sh, exit 0 = behaviour present); after every edit the harness
                      reruns the related tests and that check. Gate: new files listed (only if any),
                      test-file edits undone, build checks, a reminder if the check is missing.
    2. cross-check    in a worker's copy reset to the original code: every reproduction check on the original code (it must
                      fail there to count), then every verified check (and the related tests) on every
                      candidate patch -> rank: most checks passed first
    3. grade          candidates in rank order (MAX_CANDIDATE_GRADINGS); stop at the first solve
    4. Expert stage   all graded candidates failed, time and budget allowing: the Expert solves in a
                      fresh context with a dossier (each candidate's patch file, grading result, checks
                      passed, summary, and the verified checks), the repository reset -> gate -> grade
    5. done(k)

Worker 1's patch is graded with extract_patch (the dispatcher diffs /app); the others' with
submit_patch (their copy's diff, the same paths relative to the repository root).
"""

import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import checks, config, prompts
from .context import build as build_context
from .llm import BudgetExhausted
from .sandbox import Sandbox
from .subagent import SubAgent
from .survey import survey as run_survey
from .testfind import TestInfo, find_tests, run_check, run_tests
from .tools import Shell
from .tracing import TaskTrace

RESET_CMD = "git reset -q && git checkout -q -- . && git clean -fdq"
DIFF_CMD = "git add -N . && git diff"


def solved(ev) -> bool:
    return bool(ev) and ev["tests_failed"] == 0 and ev["tests_total"] > 0


class Session:
    """One solver (a worker, or the Expert), its copy of the repository, and the harness around it:
    auto-test after edits and the finish gate."""

    def __init__(self, runner, name: str, shell, tests: TestInfo, role: str = "worker",
                 approach: str = "", temperature=None, workdir: str = "", repro: str = "",
                 extra_checks: list = None):
        self.runner, self.name, self.shell, self.tests = runner, name, shell, tests
        self.role, self.approach = role, approach
        self.overrides = {"temperature": temperature} if temperature is not None else {}
        self.workdir = workdir          # set for a worktree copy; "" = the task's repository
        self.repro = repro              # this solver's own reproduction check (path), if any
        self.extra_checks = extra_checks or []   # verified checks from others (the Expert stage)
        self.repo_sig = None
        self.auto_runs = 0
        self.gate = {}
        self.agent = None
        self.result = None
        self.diff_text = ""
        self.last_checks = ""

    def start(self, wall: float, dossier: str = "", steps: int = 0, closing: bool = True, context: str = ""):
        """steps: state the reply budget in the prompt (v9). closing: ask for a summary when the
        agent ends without one (the v7 dossier uses it; v9 does not, so it saves the call)."""
        r = self.runner
        task = {**r.task, "workdir": self.workdir} if self.workdir else r.task
        self.agent = SubAgent(
            r.llm, self.shell, r.state, r.trace, self.role,
            prompts.SOLO_SYSTEM if self.role == "solo" else prompts.WORKER_SYSTEM,
            prompts.worker_task(task, r.survey, self.tests.describe(),
                                own_copy_of=(r.task.get("workdir") or "/app") if self.workdir else "",
                                approach=self.approach, repro_path=self.repro, dossier=dossier,
                                steps=steps, context=context),
            finish_gate=self.finish_gate, closing=prompts.WORKER_CLOSING if closing else "",
            after_step=self.after_step, label=self.name, overrides=self.overrides)
        self.repo_sig = self.sig()          # so the very first edit is detected and tested
        self.result = self.agent.run(wall_s=wall)
        return self._finished()

    def resume(self, text: str, steps: int, wall: float):
        """Continue the same history with a new message (v9: the grading result)."""
        self.auto_runs = 0
        self.repo_sig = self.sig()
        self.result = self.agent.resume(text, steps, wall)
        return self._finished()

    def _finished(self):
        self.diff_text = self.diff()
        self.runner.trace.stat("subagent", role=self.name, exit_reason=self.result.exit_reason,
                               steps=self.result.steps, diff_chars=len(self.diff_text))
        return self.result

    def sig(self) -> str:
        return self.shell.run("git status --porcelain | cksum; git diff | cksum", timeout_s=60).get("output") or ""

    def diff(self) -> str:
        checks.remove_artifacts(self.shell)
        return self.shell.run(DIFF_CMD, timeout_s=60).get("output") or ""

    def checks_to_run(self) -> list:
        own = [self.repro] if self.repro else []
        return own + [c for c in self.extra_checks if c not in own]

    def after_step(self, agent):
        """After an edit: rerun the related tests and the reproduction check(s), append the results."""
        sig = self.sig()
        changed = self.repo_sig is not None and sig != self.repo_sig
        self.repo_sig = sig
        if not changed or self.auto_runs >= config.AUTO_TEST_MAX_RUNS:
            return None
        parts = []
        if config.AUTO_TEST and self.tests.usable:
            parts.append("Related tests: " + run_tests(self.shell, self.tests))
        for path in self.checks_to_run():
            if self.shell.run(f"[ -f {path} ]", timeout_s=30).get("exit_code") != 0:
                continue
            cmd = self.runner.check_cmd(path, self.workdir or self.runner.app)
            passed, code, tail = run_check(self.shell, cmd, config.REPRO_TIMEOUT_S)
            parts.append(f"Reproduction check {path}: {'PASSES' if passed else 'fails'} (exit {code})\n{tail}")
        if not parts:
            return None
        self.auto_runs += 1
        self.last_checks = "\n\n".join(parts)
        self.runner.trace.stat("auto_test", worker=self.name, run=self.auto_runs, checks=len(parts))
        return f"<auto_test>The harness reran the checks after your edit:\n{self.last_checks}\n</auto_test>"

    def finish_gate(self, summary: str):
        """Run on every echo TASK_DONE. Returns a message to send back, or None to accept."""
        r, g = self.runner, self.gate
        checks.remove_artifacts(self.shell)
        files = checks.changed(self.shell)
        reverted = checks.revert_test_edits(self.shell, files)
        if reverted:
            files = checks.changed(self.shell)
            r.trace.stat("gate", worker=self.name, stage="tests_reverted", files=reverted[:20])
        if not g.get("status_shown") and (not files or any(st == "??" for st, _ in files)):
            g["status_shown"] = True
            r.trace.stat("gate", worker=self.name, stage="status", files=len(files))
            return prompts.finish_gate([f"{st} {p}" for st, p in files])
        if not files:
            return None          # told once already; finishing with no change is the worker's call
        if g.get("check_rejections", 0) < config.MAX_CHECK_REJECTIONS:
            problems = checks.build_problems(self.shell, files)
            if problems:
                g["check_rejections"] = g.get("check_rejections", 0) + 1
                r.trace.stat("gate", worker=self.name, stage="checks_failed", n=len(problems))
                return prompts.check_failed(problems, reverted)
        if reverted and not g.get("reverted_noted"):
            g["reverted_noted"] = True
            return prompts.tests_reverted(reverted)
        if self.repro and not g.get("repro_noted") \
                and self.shell.run(f"[ -f {self.repro} ]", timeout_s=30).get("exit_code") != 0:
            g["repro_noted"] = True
            r.trace.stat("gate", worker=self.name, stage="repro_missing")
            return (f"You have not written your reproduction check at {self.repro}. Write it now (see "
                    "the instructions), run it, make sure your change passes it, then call echo "
                    "TASK_DONE again.")
        return None


class TaskRunner:
    def __init__(self, dispatcher, llm, state, task: dict):
        self.dispatcher, self.llm, self.state, self.task = dispatcher, llm, state, task
        self.k = task["task"]
        self.t0 = time.time()
        self.trace = TaskTrace(dispatcher, self.k)
        self.sb = Sandbox(task["sandbox_url"], task["workdir"])
        self.shell = Shell(self.sb, self.trace)
        self.app = task.get("workdir") or "/app"
        self.attempts = []          # graded attempts: [{"n", "who", "ev"}]
        self.evaluated = False      # an evaluation is pending a continue_task before the next one
        self.survey = ""
        self.tests = TestInfo()
        self.tests_text = ""
        self.verified = []          # reproduction checks that fail on the original code
        self.copy_paths = []        # the workers' repository copies

    def run(self):
        """Raises DispatcherShutdown through to the caller; everything else ends the task."""
        from dispatcher import DispatcherShutdown

        reason = "error"
        try:
            reason = self._work()
        except DispatcherShutdown:
            raise
        except BudgetExhausted as e:
            reason = "budget_exhausted"
            self.trace.stat("error", error=str(e)[:500])
            self._submit_quietly()
        except Exception as e:
            reason = f"error: {type(e).__name__}"
            self.trace.stat("error", error=traceback.format_exc()[-2000:])
            self._submit_quietly()
        finally:
            self.trace.stat("task_end", reason=reason, iterations=self.trace.iterations,
                            gradings=len(self.attempts), task_s=round(time.time() - self.t0, 1),
                            elapsed_run_s=round(self.state.clock.elapsed(), 1))
        self.dispatcher.done(self.k, reason, self.trace.iterations)
        self.trace.close()

    # ---- the flow ----------------------------------------------------------------------------

    def _work(self) -> str:
        # 0. script scout
        try:
            self.survey = run_survey(self.shell, self.task)
        except Exception:
            self.survey = ""
        try:
            self.tests = find_tests(self.shell, self.task)
        except Exception as e:
            self.tests = TestInfo(note=f"test discovery failed: {type(e).__name__}")
        self.tests_text = self.tests.describe()
        self.trace.stat("scout", survey_chars=len(self.survey), test_command=self.tests.command,
                        test_exit=self.tests.exit_code, test_s=round(self.tests.seconds, 1),
                        auto_test=self.tests.usable, note=self.tests.note[:200])
        if config.MODE == "solo":
            return self._solo()

        # 1. workers in parallel; early grading: a worker that finishes with its own reproduction
        #    check passing is graded at once, and a solve stops the others
        sessions = self._workers()
        wall = max(120, min(config.ROLES["worker"]["wall_s"], self._time_left() - config.GRADE_RESERVE_S - 240))
        pool = ThreadPoolExecutor(max_workers=len(sessions))
        futures = {pool.submit(s.start, wall): s for s in sessions}
        graded = {}                                  # session name -> evaluation
        try:
            for f in as_completed(futures):
                s = futures[f]
                f.result()
                if (config.EARLY_GRADING and len(graded) < config.MAX_CANDIDATE_GRADINGS
                        and any(not g.done() for g in futures) and self._own_check_passes(s)):
                    self.trace.stat("early_grade", worker=s.name)
                    ev = self._grade(s)
                    graded[s.name] = ev
                    if solved(ev):
                        for other in sessions:
                            if other is not s and other.agent:
                                other.agent.stop_reason = "stopped: solved by another worker"
                        return "solved" if s.name == "worker1" else f"solved by {s.name}"
        finally:
            pool.shutdown(wait=False)                # stopped workers end on their own

        # 2. cross-check and rank; 3. grade the rest in rank order
        candidates = [s for s in sessions if s.diff_text.strip()]
        ranked, info = self._cross_check(candidates, sessions)
        for name, ev in graded.items():
            if name in info:
                info[name]["ev"] = ev
        for s in ranked:
            if len(self.attempts) >= config.MAX_CANDIDATE_GRADINGS:
                break
            if s.name in graded:
                continue
            ev = self._grade(s)
            info[s.name]["ev"] = ev
            if solved(ev):
                return "solved" if s.name == "worker1" else f"solved by {s.name}"

        # 4. the Expert, fresh, with what the workers learned
        if (config.EXPERT_STAGE and ranked and self._can_escalate()
                and self._time_left() > config.EXPERT_MIN_LEFT_S):
            ev = self._expert_stage(ranked, info)
            if solved(ev):
                return "solved by expert"

        if not self.attempts:
            return "no patch (no worker changed anything)"
        last = self.attempts[-1]
        graded = "no patch" if last["ev"] is None else f"failed {last['ev']['tests_failed']}/{last['ev']['tests_total']}"
        return f"{graded} after {len(self.attempts)} grading(s), last by {last['who']}"

    # ---- v9: the Expert alone -------------------------------------------------------------

    # === FEATURE 1: Expert-only agent ===
    # One model (the Expert) and one conversation per task, start to finish: no scouts, workers or
    # hand-offs, so nothing has to be passed between agents (v5-v8 lost context at each hand-off).
    def _solo(self) -> str:
        """The Expert solves in /app (one history, auto-test, finish gate) -> grade. If that was
        close, the same history continues with the result for a few steps -> grade; a worse second
        result puts the first patch back (it is submitted, and done() grades it)."""
        limits = config.ROLES["solo"]
        # [F1 step 1] scripted exploration (FEATURE 2): the code context for the Expert's first prompt
        context = ""
        if config.CONTEXT_PACK:
            try:
                context, cstats = build_context(self.shell, self.task, self.tests.files)
                self.trace.stat("context_pack", **cstats)
            except Exception as e:
                self.trace.stat("context_pack", error=f"{type(e).__name__}: {e}"[:300])
        # [F1 step 2] the ONE agent: one Session = one Expert conversation for the whole task
        s = Session(self, "solo", self.shell, self.tests, role="solo")
        # its time limit for this attempt (FEATURE 4: 10 minutes, less if the task is running late)
        wall = max(120, min(limits["wall_s"], self._time_left() - config.GRADE_RESERVE_S))
        # [F1 step 3] the Expert works in the repository until echo TASK_DONE or a limit (the loop: SubAgent.run)
        s.start(wall, steps=limits["max_steps"], closing=False, context=context)
        # [F1 step 4] grade once: the course grader runs the hidden tests and returns only 'X of Y failed'
        ev = self._grade(s)
        if solved(ev):
            return "solved"
        if ev is None:
            return "no patch (the Expert changed nothing)"
        # [F1 step 5] not solved: retry only if close (at most half the hidden tests failed) and the
        # money and time guards allow it (FEATURE 4)
        first = {"ev": ev, "diff": s.diff_text}
        close = ev["tests_total"] > 0 and ev["tests_failed"] <= config.SOLO_RETRY_MAX_FAILED * ev["tests_total"]
        if not (config.SOLO_RETRY and close and self.state.may_retry() and self.state.on_pace()
                and self._time_left() > config.SOLO_RETRY_WALL_S + config.GRADE_RESERVE_S):
            self.trace.stat("solo_retry", ran=False, close=close, on_pace=self.state.on_pace(),
                            spent=round(self.state.budget.spent, 2))
            return f"failed {ev['tests_failed']}/{ev['tests_total']} after 1 grading"
        self.trace.stat("solo_retry", ran=True, failed=ev["tests_failed"], total=ev["tests_total"])
        # the retry continues the SAME conversation with the grading result: no hand-off, nothing lost
        s.resume(prompts.continue_after_eval(ev), config.SOLO_RETRY_STEPS, config.SOLO_RETRY_WALL_S)
        if s.diff_text == first["diff"]:              # nothing changed: the graded patch stands
            self.trace.stat("patch", worker="solo", bytes=0, unchanged=True)
            return f"failed {ev['tests_failed']}/{ev['tests_total']} after 1 grading (retry changed nothing)"
        # grade again; if the retry made it worse, the first patch is submitted again (keep the better one)
        ev2 = self._grade(s)
        if solved(ev2):
            return "solved on retry"
        if ev2 is not None and ev2["tests_failed"] > first["ev"]["tests_failed"]:
            self._continue()
            size = self.dispatcher.submit_patch(self.k, first["diff"])
            self.trace.stat("patch", worker="solo", bytes=size, restored_first=True)
            ev2 = first["ev"]
        best = ev2 or first["ev"]
        return f"failed {best['tests_failed']}/{best['tests_total']} after {len(self.attempts)} grading(s)"

    def _n_workers(self) -> int:
        t = self.state.clock.elapsed()
        n = 3 if t < config.TWO_WORKERS_AFTER_S else 2 if t < config.ONE_WORKER_AFTER_S else 1
        return max(1, min(n, config.MAX_WORKERS, len(config.WORKER_PLAN)))

    def _workers(self) -> list:
        n = self._n_workers()
        approach, temp = config.WORKER_PLAN[0]
        sessions = [Session(self, "worker1", self.shell, self.tests, approach=approach, temperature=temp,
                            repro=f"{config.REPRO_DIR}1_{self.k}/run.sh")]
        for i in range(2, n + 1):
            s = self._worktree_session(i)
            if s:
                sessions.append(s)
        self.trace.stat("workers", planned=n, started=len(sessions))
        return sessions

    def check_cmd(self, path: str, target: str) -> str:
        """Run a reproduction check against the repository copy at target. Checks are told to use
        relative paths, but often cd into an absolute repository path; every known repository root
        in the script is rewritten to target so it tests that copy."""
        roots = sorted({self.app, *self.copy_paths}, key=len, reverse=True)
        subs = " ".join(f"-e 's#{r}#{target}#g'" for r in roots if r != target)
        return f"sed {subs} {path} | bash" if subs else f"bash {path}"

    def _app_mb(self) -> int:
        if not hasattr(self, "_mb"):
            out = self.shell.run(f"du -sm {self.app} 2>/dev/null | cut -f1", timeout_s=120).get("output") or ""
            self._mb = int(out.split()[0]) if out.split() and out.split()[0].isdigit() else 10 ** 6
        return self._mb

    def _make_copy(self, path: str):
        """A full copy of the repository at path (everything: submodules, generated files,
        dependencies inside it), so its tests behave as in /app. A git worktree is not enough:
        it lacks everything that is not a tracked file. Returns a Shell rooted there, or None."""
        if self._app_mb() > config.COPY_MAX_MB:
            return None
        r = self.shell.run(f"rm -rf {path} && cp -a {self.app} {path} && echo ok", timeout_s=600)
        if "ok" not in (r.get("output") or ""):
            return None
        self.copy_paths.append(path)
        setup = f'export PYTHONPATH="{path}:{path}/src${{PYTHONPATH:+:$PYTHONPATH}}"'
        return Shell(Sandbox(self.sb.url, path), self.trace, setup=setup, forbid=self.app)

    def _worktree_session(self, i: int):
        """Worker i in its own full copy, used only if the related tests behave there as in /app."""
        path = f"{config.WORKTREE_DIR}{i}_{self.k}"
        shell = self._make_copy(path)
        if shell is None:
            self.trace.stat("worktree", worker=i, ok=False,
                            why=f"no copy (/app {self._app_mb()} MB, limit {config.COPY_MAX_MB})")
            return None
        tests = self.tests
        if tests.command:
            _passed, code, _tail = run_check(shell, tests.command, config.TESTFIND_TIMEOUT_S)
            if code != self.tests.exit_code:
                self.trace.stat("worktree", worker=i, ok=False, why=f"tests exit {code} vs {self.tests.exit_code} in /app")
                return None
        self.trace.stat("worktree", worker=i, ok=True)
        approach, temp = config.WORKER_PLAN[i - 1]
        return Session(self, f"worker{i}", shell, tests, approach=approach, temperature=temp, workdir=path,
                       repro=f"{config.REPRO_DIR}{i}_{self.k}/run.sh")

    # ---- cross-check -------------------------------------------------------------------------

    def _cross_check(self, candidates: list, sessions: list) -> tuple:
        """Rank candidates by how many verified reproduction checks (from all workers) they pass,
        then the related tests, then whether the worker finished. A check counts only if it fails
        on the original code. Returns (ranked candidates, per-candidate info)."""
        info = {s.name: {"session": s, "passes": [], "tests_pass": None, "applies": True, "ev": None}
                for s in candidates}
        if len(candidates) < 2:
            return candidates, info
        # reuse a worker's copy (reset to the original code) rather than making another one
        copies = [s for s in sessions if s.workdir]
        if copies:
            xpath, xshell = copies[0].workdir, copies[0].shell
        else:
            xpath = f"{config.XCHECK_DIR}_{self.k}"
            xshell = self._make_copy(xpath)
        if xshell is None:
            self.trace.stat("xcheck", ok=False)
            return sorted(candidates, key=self._fallback_key), info
        repros = [s.repro for s in sessions
                  if s.repro and self.shell.run(f"[ -f {s.repro} ]", timeout_s=30).get("exit_code") == 0]
        for path in repros:                     # must fail on the original code
            xshell.run(RESET_CMD, timeout_s=60)
            passed, code, _tail = run_check(xshell, self.check_cmd(path, xpath), config.REPRO_TIMEOUT_S)
            if not passed and code not in (None, -1):
                self.verified.append(path)
        tests = self.tests
        patch = f"{xpath}.patch"
        for s in candidates:
            xshell.run(RESET_CMD, timeout_s=60)
            self.sb.write_text(patch, s.diff_text)
            if xshell.run(f"git apply {patch}", timeout_s=60).get("exit_code") != 0:
                info[s.name]["applies"] = False
                continue
            for path in self.verified:
                if run_check(xshell, self.check_cmd(path, xpath), config.REPRO_TIMEOUT_S)[0]:
                    info[s.name]["passes"].append(path)
            if tests.usable:
                info[s.name]["tests_pass"] = run_check(xshell, tests.command, config.AUTO_TEST_TIMEOUT_S)[0]
        xshell.run(RESET_CMD, timeout_s=60)

        def key(s):
            i = info[s.name]
            return (-i["applies"], -len(i["passes"]), -(i["tests_pass"] is True),
                    -(s.result is not None and s.result.exit_reason == "done"), s.name)
        ranked = sorted(candidates, key=key)
        self.trace.stat("ranked", verified=len(self.verified), order=[
            (s.name, len(info[s.name]["passes"]), info[s.name]["tests_pass"], info[s.name]["applies"]) for s in ranked])
        return ranked, info

    @staticmethod
    def _fallback_key(s):
        return (-(s.result is not None and s.result.exit_reason == "done"), s.name)

    # ---- Expert stage ------------------------------------------------------------------------

    def _expert_stage(self, ranked: list, info: dict):
        # The last graded patch stays with the dispatcher until the Expert has a change to grade
        # (_grade calls continue_task only then), so an Expert that produces nothing keeps it.
        self.shell.run(RESET_CMD, timeout_s=120)
        # with a single candidate there was no cross-check: verify the workers' checks now, on the
        # original code in /app (a check counts only if it fails there)
        if not self.verified:
            for s in ranked:
                if s.repro and self.shell.run(f"[ -f {s.repro} ]", timeout_s=30).get("exit_code") == 0:
                    passed, code, _tail = run_check(self.shell, self.check_cmd(s.repro, self.app),
                                                    config.REPRO_TIMEOUT_S)
                    if not passed and code not in (None, -1):
                        self.verified.append(s.repro)
        cdir = f"{config.CANDIDATE_DIR}_{self.k}"
        parts = []
        for s in ranked:
            i = info[s.name]
            path = f"{cdir}/{s.name}.diff"
            self.sb.write_text(path, s.diff_text)
            ev = i["ev"]
            graded = ("not graded" if ev is None else
                      f"graded: {ev['tests_failed']} of {ev['tests_total']} hidden tests failed")
            checks_line = (f"passes {len(i['passes'])} of {len(self.verified)} verified reproduction checks"
                           + (f"; related tests {'pass' if i['tests_pass'] else 'fail'}"
                              if i["tests_pass"] is not None else ""))
            diff = s.diff_text
            if len(diff) > config.EXPERT_CANDIDATE_DIFF_CHARS:
                diff = diff[:config.EXPERT_CANDIDATE_DIFF_CHARS] + f"\n... [cut; full patch in {path}]"
            parts.append(f"### {s.name} (approach: {s.approach}) — {graded}; {checks_line}\n"
                         f"Patch file: {path}\nSummary: {(s.result.summary if s.result else '') or '(none)'}\n"
                         f"```diff\n{diff}\n```")
        for path in self.verified:
            body = self.shell.run(f"head -c 1500 {path}", timeout_s=30).get("output") or ""
            parts.append(f"### Verified reproduction check {path} (fails on the original code)\n```bash\n{body}\n```")
        dossier = "\n\n".join(parts)
        wall = max(120, min(config.ROLES["expert_solver"]["wall_s"], self._time_left() - config.GRADE_RESERVE_S))
        expert = Session(self, "expert_solver", self.shell, self.tests, role="expert_solver",
                         extra_checks=list(self.verified))
        self.trace.stat("expert_stage", candidates=len(ranked), verified=len(self.verified),
                        dossier_chars=len(dossier))
        expert.start(wall, dossier=dossier)
        return self._grade(expert)

    # ---- grading and helpers -----------------------------------------------------------------

    def _grade(self, s: Session):
        """Grade one solver's current change: /app via extract_patch, a copy via submit_patch.
        With no change, nothing is graded and the last graded patch stays the task's result."""
        checks.remove_artifacts(s.shell)
        checks.revert_test_edits(s.shell, checks.changed(s.shell))     # also after limit exits
        empty = (not checks.changed(s.shell)) if not s.workdir else not s.diff_text.strip()
        if empty:
            self.trace.stat("patch", worker=s.name, bytes=0, kept_last=bool(self.attempts))
            return None
        self._continue()
        if not s.workdir:
            size = self.dispatcher.extract_patch(self.k)
        else:
            # the diff captured when the worker finished: its copy may since have been reset and
            # reused by the cross-check
            size = self.dispatcher.submit_patch(self.k, s.diff_text) if s.diff_text.strip() else 0
        self.trace.stat("patch", worker=s.name, bytes=size)
        ev = None
        if size:
            t0 = time.time()
            ev = self.dispatcher.evaluate(self.k)
            self.evaluated = True
            self.trace.stat("eval", worker=s.name, seconds=round(time.time() - t0, 1), **ev)
        self.attempts.append({"n": len(self.attempts) + 1, "who": s.name, "ev": ev})
        return ev

    def _continue(self):
        """continue_task is needed only after an evaluation (it deletes the graded patch)."""
        if self.evaluated:
            self.dispatcher.continue_task(self.k)
            self.evaluated = False

    def _own_check_passes(self, s: Session) -> bool:
        """Early-grading test: the worker finished, changed something, and its own reproduction
        check passes on its copy."""
        if not (s.result and s.result.exit_reason == "done" and s.diff_text.strip() and s.repro):
            return False
        if s.shell.run(f"[ -f {s.repro} ]", timeout_s=30).get("exit_code") != 0:
            return False
        return run_check(s.shell, self.check_cmd(s.repro, s.workdir or self.app), config.REPRO_TIMEOUT_S)[0]

    def _can_escalate(self) -> bool:
        return self.state.may_escalate() and self._time_left() > config.MIN_ATTEMPT_S

    def _time_left(self) -> float:
        return config.TASK_WALL_S - (time.time() - self.t0)

    def _submit_quietly(self):
        """After a crash: write /app's current diff as the patch, so done() grades it. Not when an
        evaluation is pending: then that evaluation is the result."""
        from dispatcher import DispatcherShutdown
        if self.evaluated:
            return
        try:
            self.dispatcher.extract_patch(self.k)
        except DispatcherShutdown:
            raise
        except Exception:
            pass
