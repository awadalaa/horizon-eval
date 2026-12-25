from __future__ import annotations

import random

from .tasks import Outcome, Task, evaluate
from .types import Action

TOOL_SPECS = [
    {"name": "ls", "description": "List file paths, optionally under a prefix.", "params": {"prefix": False}},
    {"name": "read", "description": "Read a file.", "params": {"path": True}},
    {"name": "write", "description": "Create or overwrite a file.", "params": {"path": True, "content": True}},
    {"name": "delete", "description": "Delete a file.", "params": {"path": True}},
    {"name": "finish", "description": "Declare the task complete.", "params": {}},
]
_REQUIRED = {t["name"]: [p for p, req in t["params"].items() if req] for t in TOOL_SPECS}

TRANSIENT_MSG = "ERROR: transient failure (503), please retry"


class Environment:
    """In-memory workspace with seeded transient-fault injection."""

    def __init__(self, task: Task, fault_rate: float, rng: random.Random, max_steps: int):
        self.task = task
        self.files = dict(task.files)
        self.reads: set[str] = set()
        self.fault_rate = fault_rate
        self.rng = rng
        self.max_steps = max_steps
        self.n_steps = 0
        self.done = False

    @property
    def out_of_budget(self) -> bool:
        return self.n_steps >= self.max_steps

    def step(self, action: Action) -> tuple[str, str]:
        """Returns (observation, kind) where kind is none|transient|invalid|tool."""
        self.n_steps += 1
        if action.tool == "finish":
            self.done = True
            return "Finished.", "none"
        if self.rng.random() < self.fault_rate:
            return TRANSIENT_MSG, "transient"
        if action.tool not in _REQUIRED:
            return f"ERROR: unknown tool '{action.tool}'", "invalid"
        missing = [p for p in _REQUIRED[action.tool] if p not in action.args]
        if missing:
            return f"ERROR: missing argument(s) {missing}", "invalid"
        path = action.args.get("path", "")
        if action.tool == "ls":
            prefix = action.args.get("prefix", "")
            return "\n".join(sorted(p for p in self.files if p.startswith(prefix))) or "(empty)", "none"
        if action.tool == "write":
            self.files[path] = action.args["content"]
            return f"Wrote {len(action.args['content'])} chars to {path}", "none"
        if path not in self.files:
            return f"ERROR: no such file '{path}'", "tool"
        if action.tool == "delete":
            del self.files[path]
            return f"Deleted {path}", "none"
        self.reads.add(path)
        return self.files[path], "none"

    def outcome(self) -> Outcome:
        return evaluate(self.task, self.files, self.reads)
