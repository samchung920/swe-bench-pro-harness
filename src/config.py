"""Harness settings: model tiers, prices, per-role limits, run-wide guards.

The course API settings are environment variables, not config: CS2680_API_KEY and
CS2680_MODEL_EXPERT / CS2680_MODEL_STANDARD / CS2680_MODEL_STARTER (exported on the host,
passed in by run_all.py) and CS2680_BASE_URL (set by run_all.py to the egress proxy, the agent
container's only way to the API). Read them with os.environ; never hard-code the URL.

Every limit here is a first guess. After a traced run, reset each to about 2x the p95 of the
tasks that succeeded.
"""

import os

# ---- models ------------------------------------------------------------------------------

TIER_ENV = {
    "expert": "CS2680_MODEL_EXPERT",
    "standard": "CS2680_MODEL_STANDARD",
    "starter": "CS2680_MODEL_STARTER",
}


def model_id(tier: str) -> str:
    return os.environ[TIER_ENV[tier]]


# USD per 1M tokens: (input, cached input, output)
PRICES = {
    "expert": (2.00, 0.10, 10.00),
    "standard": (0.08, 0.004, 0.28),
    "starter": (0.01, 0.0005, 0.04),
}

# ---- per-role limits ---------------------------------------------------------------------
# max_steps: model calls; wall_s: wall-clock seconds for this run of the role;
# output_limit: characters of each command's output shown to the model.

ROLES = {
    # Scouts were on Starter; in the first traced run Starter looped on no-op commands and ran
    # out of output tokens mid-reasoning, so they now use Standard.
    "code_scout": dict(tier="standard", max_steps=20, wall_s=5 * 60, max_tokens=8192, temperature=0.2,
                       output_limit=6000),
    "test_scout": dict(tier="standard", max_steps=20, wall_s=8 * 60, max_tokens=8192, temperature=0.2,
                       output_limit=6000),
    # v7: up to three Standard workers per task in parallel (independent tries); the Expert solves
    # in a fresh context only when all of their graded candidates failed.
    "worker": dict(tier="standard", max_steps=100, wall_s=20 * 60, max_tokens=16384, temperature=0.6,
                   output_limit=10_000),
    "expert_solver": dict(tier="expert", max_steps=70, wall_s=14 * 60, max_tokens=12000, temperature=None,
                          output_limit=10_000),
    "expert": dict(tier="expert", max_tokens=8192),
    # v9: the Expert alone, one history per task. compact_at: this role's own compaction threshold.
    # === FEATURE 1 + FEATURE 4: the Expert's limits per task (40 replies, 10 minutes) ===
    # tier: the Expert model; max_steps: replies per attempt; wall_s: time per attempt; output_limit:
    # characters of each command's output the Expert sees
    "solo": dict(tier="expert", max_steps=40, wall_s=10 * 60, max_tokens=8000, temperature=None,
                 output_limit=6000, compact_at=80_000),
}

# ---- v9 task flow (MODE = "solo") ----------------------------------------------------------
# script scout -> the Expert alone in the repository (auto-test after edits, finish gate) -> grade
# -> only if close (at most SOLO_RETRY_MAX_FAILED of the hidden tests failed): the same history
# continues with the result for a few more steps -> grade; if that is worse, the first patch is
# put back. "workers" is the v7/v8 flow below.
MODE = "solo"
SOLO_RETRY = True
SOLO_RETRY_MAX_FAILED = 0.5           # fraction of hidden tests failing that still counts as close
SOLO_RETRY_STEPS = 10
# Optional: a retry only while the average spend per opened task is under PACE_USD_PER_TASK. Off:
# reaching the $10 limit only stops grading (completed tasks keep their results), and the run-wide
# guards (no retry from RETRY_BELOW_USD, no calls from STOP_CALLS_AT_USD) keep the last dollar or
# so for first attempts.
PACE_LIMIT = False
PACE_USD_PER_TASK = 0.33
# Scripted code context in the Expert's first prompt (src/context.py): where the task's names are
# defined, outlines of the files it names, the related tests' mentions of those names.
CONTEXT_PACK = True
CONTEXT_PACK_CHARS = 40_000             # ~11k tokens: ~$0.02 once, then cached
CONTEXT_DEFS_PER_NAME = 2
CONTEXT_WINDOW = (3, 45)                # lines before / after a definition line
CONTEXT_WINDOW_CHARS = 5000
CONTEXT_MAX_S = 60                      # time for all the definition lookups
SOLO_RETRY_WALL_S = 5 * 60

# ---- v5 task flow ---------------------------------------------------------------------------
# script scout (survey + confirmed test command) -> Standard worker, one history:
#   auto-test after edits; plan checkpoint -> Expert plan check; Expert takes over when stuck;
#   gate (build checks, Expert diff review) -> grade -> [failed] Expert continues the same history.

USE_LLM_SCOUTS = False        # v1's LLM scouts; the script scout (survey.py, testfind.py) replaces them
SURVEY_CHARS = 3000
SCOUT_REPORT_CHARS = 4000

# Test discovery and auto-test (src/testfind.py).
TESTFIND_TIMEOUT_S = 130            # slower than AUTO_TEST_IF_BASELINE_UNDER_S is not rerun anyway
AUTO_TEST = True
AUTO_TEST_TIMEOUT_S = 180
AUTO_TEST_IF_BASELINE_UNDER_S = 120   # only rerun after edits if the first run was this fast
AUTO_TEST_MAX_RUNS = 10               # per attempt
TEST_TAIL_CHARS = 1500

# Plan checkpoint: at this worker step, the worker writes its plan (a no-tools reply in the same
# history) and the Expert checks it.
PLAN_CHECKPOINT_STEP = 10

# Expert takeover on the same history: the next TAKEOVER_TURNS replies come from the Expert.
TAKEOVER_TURNS = 5
SAME_TEST_FAIL_RUNS = 3               # stuck: the same auto-test failure this many runs in a row
EXPERT_TURN_MAX_TOKENS = 12000

# ---- v7 -----------------------------------------------------------------------------------
# Workers per task, in parallel, each with its own copy of the repository (/app, then full copies)
# and its own starting approach. v8 keeps all three for the whole run: in v7 the late tasks got
# fewer workers and no Expert stage, and all of them failed. Fewer only as an emergency brake.
MAX_WORKERS = 3
WORKER_PLAN = [("tests", 0.6), ("code", 0.8), ("specs", 0.9)]   # (starting approach, temperature)
TWO_WORKERS_AFTER_S = 180 * 60
ONE_WORKER_AFTER_S = 210 * 60

# v8 early grading: a worker that finishes with its own reproduction check passing is graded at once
# while the others keep working; a solve stops them.
EARLY_GRADING = True
EXPERT_MIN_LEFT_S = 15 * 60             # the Expert stage starts only with this much task time left
WORKTREE_DIR = "/work/w"                # worker n>1 works in a full copy at f"{WORKTREE_DIR}{n}_{task}"
COPY_MAX_MB = 2000                      # no extra workers if /app is bigger (copy time and disk)
XCHECK_DIR = "/work/xcheck"             # cross-check copy, used only when no worker copy exists
CANDIDATE_DIR = "/work/candidates"      # candidate patches saved for the Expert

# Each worker writes a reproduction check at f"{REPRO_DIR}{n}/run.sh" (exit 0 = behaviour present).
REPRO_DIR = "/tmp/repro_w"
REPRO_TIMEOUT_S = 90

# Gradings: candidates in rank order, then the Expert's attempt.
MAX_CANDIDATE_GRADINGS = 3
EXPERT_STAGE = True
EXPERT_CANDIDATE_DIFF_CHARS = 8000      # per candidate, in the Expert's dossier

# v5/v6 Expert machinery, off in v7 (the code stays):
PLAN_CHECKPOINT_ENABLED = False
MAX_TAKEOVERS = 0
EXPERT_CONTEXT_TOKENS = 35_000
EXPERT_KEEP_RECENT = 6
REVIEW_BEFORE_GRADING = False         # v5/v6's Expert diff review: it said REVISE every time

# Each task gets at most this much wall time in all (work and gradings). A retry needs at least
# MIN_ATTEMPT_S left; GRADE_RESERVE_S is kept back from each attempt for its grading.
TASK_WALL_S = 25 * 60 if MODE == "solo" else 55 * 60
MIN_ATTEMPT_S = 8 * 60
GRADE_RESERVE_S = 4 * 60

# Context compaction (SubAgent): once a history passes COMPACT_AT_TOKENS (estimated), old tool
# outputs are replaced by a stub with their first COMPACT_KEEP_HEAD characters; the last
# COMPACT_KEEP_RECENT tool results and every user/assistant message stay whole. It rewrites the
# cached prefix, so it runs only when the threshold is crossed.
COMPACT_AT_TOKENS = 100_000
COMPACT_KEEP_RECENT = 12
COMPACT_KEEP_HEAD = 300
CHARS_PER_TOKEN = 3.5

# What the Expert sees of the current change.
EXPERT_DIFF_CHARS = 40_000

# Pre-submit checks (src/checks.py): build/syntax rejections sent back to a worker per attempt.
MAX_CHECK_REJECTIONS = 2

# Tell an agent how much budget it has left once it is this close to a limit.
WARN_STEPS_LEFT = 10
WARN_WALL_LEFT_S = 3 * 60

# A reply cut off at max_tokens is retried once with this cap.
RETRY_MAX_TOKENS = 32768
# Consecutive replies without a usable tool call before the run ends.
MAX_FORMAT_ERRORS = 3

# ---- tools -------------------------------------------------------------------------------

CMD_TIMEOUT_S = 120          # default per command
CMD_TIMEOUT_MAX_S = 600      # the model may ask for up to this
OUTPUT_LIMIT = 10_000        # characters shown to the model; head and tail half each
FULL_OUTPUT_DIR = "/work/agent_out"   # outside the repo, so never in the patch
# The same command with the same output this many times: warn; twice this: stop.
REPEAT_WARN = 3

# ---- orchestration -----------------------------------------------------------------------

MAX_LIVE = 5                 # the dispatcher's limit on open tasks

# === FEATURE 4: time and cost limits ===
# Run-wide guards, in USD of estimated spend and seconds since the first task was opened.
ESCALATE_BELOW_USD = 8.5     # the Expert stage starts only below this
RETRY_BELOW_USD = 8.5        # any retry only below this
NO_RETRY_AFTER_S = 3 * 3600 + 15 * 60   # no new retry after this (a grading takes <= 35 min)
STOP_CALLS_AT_USD = 9.5      # no new model calls at or above this
RUN_LIMIT_S = 4 * 3600
FINISH_ALL_AT_S = 3 * 3600 + 45 * 60   # stop working and call done() on open tasks
