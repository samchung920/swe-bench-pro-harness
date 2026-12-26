"""Per-task trace: the course trace (dispatcher.logger(k)) plus a sidecar stats file.

Several threads write to one task (parallel subagents later), so every write takes the
task's lock. `iteration` counts model calls across all of a task's subagents; tool calls
carry the iteration of the model call that issued them. The leaderboard reads turn counts
from the course trace.

stats.jsonl (madsOpt_logs/<k>/, writable by the agent) holds what the course trace has no
field for: role, cached tokens, latency, tool time, grading time. tools/profile.py reads it.
"""

import json
import os
import threading
import time


class TaskTrace:
    def __init__(self, dispatcher, k: int):
        self.k = k
        self.log = dispatcher.logger(k)
        self._lock = threading.Lock()
        self.iterations = 0
        path = os.path.join("madsOpt_logs", str(k), "stats.jsonl")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._stats = open(path, "a", buffering=1)
        except OSError:
            self._stats = None

    def next_iteration(self) -> int:
        with self._lock:
            self.iterations += 1
            return self.iterations

    def api_request(self, iteration, prompt_tokens, completion_tokens, total_tokens, model_id):
        with self._lock:
            self.log.api_request(iteration, prompt_tokens, completion_tokens, total_tokens, model_id)

    def api_retry(self, iteration, error, backoff_s):
        with self._lock:
            self.log.api_retry(iteration, error, backoff_s)

    def tool_call(self, iteration, name, args):
        with self._lock:
            self.log.tool_call(iteration, name, args)

    def tool_result(self, iteration, name, result, is_error):
        with self._lock:
            self.log.tool_result(iteration, name, result, is_error)

    def stat(self, kind: str, **fields):
        if not self._stats:
            return
        line = {"t": round(time.time(), 3), "kind": kind, **fields}
        with self._lock:
            self._stats.write(json.dumps(line, default=str) + "\n")

    def close(self):
        with self._lock:
            if self._stats:
                self._stats.close()
                self._stats = None
