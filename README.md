# A single-model coding-agent harness for SWE-bench Pro

A harness that turns one LLM into a software engineer: it opens a real repository, reads the
issue, edits the code, checks its own work and submits a patch for hidden tests. Built for the
harness competition in CS 2680, Modern AI Systems (Harvard SEAS, Fall 2026). Sole author:
Samuel Chung.

**Result:** 19 of 26 SWE-bench Pro tasks solved, at $0.51 and 4 min 43 s per solved task.
That put it at rank 1 (the Pareto front) of 64 students on the course leaderboard. Its 19
solves were tied for second most, and it was the fastest per solve of any harness that solved
18 or more.

![Harness flow](docs/harness-flow.png)

## The assignment

CS 2680 is a graduate course on building and serving AI systems. In Assignment 3, every student
wrote a harness for the same 26 tasks drawn from
[SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro). Each task is a real issue in a
real open-source repository, checked by hidden tests that fail before the fix and must pass after
it.

The course supplied the framework, and the harness supplied everything else:

- **Containers.** Each task runs in its own Docker container, at the repository's starting
  commit and with no network. The harness runs in a separate agent container and reaches each
  task through a small HTTP shell server.
- **Grading.** A dispatcher opens tasks (at most 5 at once), extracts the `git diff` as the
  patch, and grades it on a fresh copy of the task image. It returns only how many hidden tests
  failed.
- **Limits.** Each run gets $10 of model calls and 4 hours of wall clock. The models are three
  course-hosted tiers, Expert ($2 / $10 per million input / output tokens), Standard and Starter.
  The course does not name the underlying models.

Submissions were ranked by skyline over three metrics: tasks solved, cost per solved task, and
time per solved task. Rank 1 is every submission that no other submission matches or beats on
all three.

## How the harness works

One model, the Expert, works each task alone in one conversation. The labels F1 to F7 match the
`FEATURE` comments in the code.

1. **Open up to 5 tasks at once** (F4), one thread per task. A shared budget and clock see every
   thread.
2. **Scripted exploration, no model** (F3b). Plain shell scripts map the repository layout, find
   the code named in the issue, and find and run a test command once to confirm it works. All of
   it goes into the first prompt, so the model starts where it would otherwise be after a dozen
   replies (`survey.py`, `testfind.py`, `context.py`).
3. **The Expert loop** (F1, F2). The Expert replies with 3 to 6 bash calls at a time (F3c). The
   harness runs them and appends the outputs (F3a). The conversation is only ever appended to, so
   about 95% of each request is served from the prompt cache at a twentieth of the input price.
   The loop stops at `echo TASK_DONE` or at 40 replies and 10 minutes.
4. **Finish gate** (F7). Before any grading, scripts undo edits to existing test files, remove
   stray files, and check that the project still builds. If they find a problem, they send it
   back to the Expert.
5. **Grade once.** A solved task is done. A task with more than half its tests failing is far off,
   so the harness gives up on it rather than spend more.
6. **Retry close misses** (F5). The same conversation gets 10 more replies with the grading
   result, then a second grading. If the new patch is worse, the first is resubmitted.
7. **Budget guards** (F4). No retries above $8.50 spent, and no model calls above $9.50, so every
   task gets a full first attempt.

## How it got there

![Leaderboard runs by design](docs/runs-by-design.png)

The first designs used several models per task:

- v1 had cheap scouts explore the repository and a Standard-model worker make the fix, with the
  Expert called in after failures.
- v7 ran three parallel workers, then had the Expert solve from scratch if all three failed.

Adding stages added solves, from 9 to 15, but each stage cost minutes and handoffs lost context.
The stronger model re-did the scouts' exploration instead of trusting it, and runs took 2 to 3.6
hours.

v9 replaced the scouts with scripts and the team with the Expert alone. It solved 17 in about an
hour on its first run.

| Version | Design | Solved | Cost / solved | Time / solved |
|---|---|---|---|---|
| v1 | LLM scouts, Standard worker, Expert on failure | 9/26 | $0.30 | 24:13 |
| v5 | One history, scripted scout, Expert takeover and review | 12/26 | $0.58 | 10:35 |
| v7 | Three parallel Standard workers, Expert fallback | 15/26 | $0.48 | 12:07 |
| v8 | v7 with early grading | cancelled | | |
| v9 | Expert alone, scripted context, close-miss retry | 17/26 | $0.56 | 3:45 |
| v10 | v9 with retry on every failure | 14/26 | $0.69 | 5:45 |
| **v9 (final)** | **same code as v9** | **19/26** | **$0.51** | **4:43** |

Two lessons came out of this:

- **One model with good context beats a team.** Scripted exploration gave the Expert the same
  orientation the LLM scouts had, at no model cost and in seconds. A single conversation lost
  nothing in handoffs.
- **Change one thing per run.** v10 changed three things at once and regressed on all three
  metrics.

Identical v9 code scored 14, 17, 18 and 19 across four runs. On a slow API day, the last tasks
ran short of budget, which moved the result by several tasks.

## Compared with frontier models

Scale AI's [public SWE-bench Pro leaderboard](https://labs.scale.com/leaderboard/swe_bench_pro)
(read December 2026) runs each model in a standard agent scaffold on the 731-task public set:

| System | Resolve rate |
|---|---|
| **This harness (course subset, 26 tasks)** | **73% (19/26; 95% CI 54–86%)** |
| Muse Spark 1.1 (mini-swe-agent) | 61.5% |
| GPT-5.4 xHigh (mini-swe-agent) | 59.1% |
| Claude Opus 4.6, thinking (mini-swe-agent) | 51.9% |
| Gemini 3.1 Pro, thinking (mini-swe-agent) | 46.1% |
| Claude Sonnet 4.5 | 43.6% |

The two numbers are not directly comparable:

- **Different tasks.** The course picked its own 26 tasks, which may be easier or harder than the
  full set.
- **Small sample.** 26 tasks is small, hence the wide interval.
- **Different scoring.** A task counts as solved here when the course's hidden tests pass.

What the comparison does show is that a model priced at $2 / $10 per million tokens, with a
purpose-built harness and $10 for the whole run, is in the same range as the best published
frontier-model results.

## Hardware and software

- **Leaderboard runs:** course-hosted infrastructure; the hardware is not published. The agent
  container is `python:3.11-slim` with `openai` 3.29.0, the course's image. Each run has 4 hours,
  $10 and at most 5 open tasks, and each grading has a 35-minute limit.
- **Development and local tests:** Apple M2 (8 cores, 8 GB), macOS 14.5, Docker 29.8.1. The
  task images are linux/amd64 and run under emulation, so local timings ran slower than on the
  leaderboard.
- **Models:** all model calls go to the course's Expert tier through its API router (OpenAI
  chat-completions format). The course priced it at $2.00 per million input tokens, $0.10 cached
  and $10.00 output.

## Repository layout

```
src/
  agentic_loop.py   orchestrator: keeps up to 5 tasks open, one thread each
  task_runner.py    one task from open to done: scout, Expert loop, gate, grade, retry
  subagent.py       the append-only model loop (bash calls in, outputs appended)
  survey.py         scripted repository survey (no model)
  testfind.py       scripted test discovery and confirmation (no model)
  context.py        scripted code context for the first prompt (no model)
  checks.py         finish gate: test-file reverts, stray files, build checks
  prompts.py        all prompts (worker prompt adapted from mini-swe-agent, MIT)
  config.py         limits, prices, guards
  llm.py, tools.py, state.py, tracing.py, expert.py
docs/
  harness-flow.png, runs-by-design.png
  PROMPT_CHANGELOG.md   every prompt change and its general reason
requirements.txt        the one third-party dependency (openai)
THIRD_PARTY_NOTICES.md  license for the prompt adapted from mini-swe-agent
```

The design history is still in the code. `subagent.py` and `expert.py` also serve the multi-agent
modes of earlier versions (`config.MODE`), and the final runs use `MODE = "solo"`.

## What is not here

This is a reference copy of the final harness, not a runnable package. The code imports the
course's framework, which is not included, so it runs only inside the course environment:

- the dispatcher and grader;
- the task images;
- `src/sandbox.py` and `src/sandbox_server.py`, which the course wrote.

The course repository, the session logs and the API keys also stay private.
