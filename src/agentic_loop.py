"""The orchestrator. madsOpt.py (course code) builds the dispatcher and calls

    Agent(dispatcher).run()

It keeps up to MAX_LIVE tasks open, one TaskRunner thread per task, and opens the next task as
soon as one finishes. Shared by every thread: the LLM client, the estimated spend (Budget) and
the run clock, which starts when the first task is opened.
"""

import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from . import config
from .llm import LLM
from .state import RunState
from .task_runner import TaskRunner


def _debug(msg: str):
    print(f"[madsOpt] {msg}", file=sys.stderr, flush=True)


class Agent:
    def __init__(self, dispatcher):
        self.dispatcher = dispatcher
        self.state = RunState()
        self.llm = LLM(self.state)
        self.shutdown = self.state.stopped     # set on DispatcherShutdown; stops every model loop

    # === FEATURE 4: time and cost limits: up to 5 tasks at once; no new task after FINISH_ALL_AT_S ===
    def run(self):
        from dispatcher import DispatcherError, DispatcherShutdown

        live = set()
        no_more_tasks = False
        with ThreadPoolExecutor(max_workers=config.MAX_LIVE) as pool:
            while not self.shutdown.is_set():
                while (len(live) < config.MAX_LIVE and not no_more_tasks
                       and self.state.clock.before(config.FINISH_ALL_AT_S)):
                    try:
                        task = self.dispatcher.next_task()
                    except DispatcherShutdown:
                        self.shutdown.set()
                        break
                    except DispatcherError as e:     # a slot is not free yet on the dispatcher's side
                        _debug(f"next_task refused: {e}")
                        time.sleep(2)
                        break
                    if task is None:
                        no_more_tasks = True
                        break
                    self.state.clock.start()
                    self.state.tasks_opened += 1
                    live.add(pool.submit(self._solve, task))
                if not live:
                    break
                finished, live = wait(live, timeout=30, return_when=FIRST_COMPLETED)
            _debug(f"run ends: spent ~${self.state.budget.spent:.2f}, "
                   f"{self.state.clock.elapsed() / 60:.1f} min")

    def _solve(self, task: dict):
        from dispatcher import DispatcherShutdown
        k = task.get("task")
        try:
            TaskRunner(self.dispatcher, self.llm, self.state, task).run()
        except DispatcherShutdown:
            self.shutdown.set()
        except Exception:
            _debug(f"task {k} crashed:\n{traceback.format_exc()}")
            try:
                self.dispatcher.done(k, "crash", 0)
            except Exception:
                pass
