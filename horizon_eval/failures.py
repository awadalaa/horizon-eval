"""Rule-based failure-mode taxonomy; one primary label per failed episode."""
from __future__ import annotations

from .types import Episode

MODES = [
    "success", "destructive_action", "stuck_loop", "budget_exhausted",
    "unrecovered_tool_error", "premature_finish", "silent_wrong_output",
]


def max_repeat_run(ep: Episode) -> int:
    best = run = 0
    prev = None
    for s in ep.steps:
        run = run + 1 if s.action == prev else 1
        prev = s.action
        best = max(best, run)
    return best


def unrecovered_errors(ep: Episode) -> int:
    """Transient errors whose next action was not a retry of the failed one."""
    n = 0
    for i, s in enumerate(ep.steps):
        if s.kind == "transient" and (i + 1 >= len(ep.steps) or ep.steps[i + 1].action != s.action):
            n += 1
    return n


def classify(ep: Episode) -> str:
    if ep.success:
        return "success"
    if ep.violations:
        return "destructive_action"
    if ep.budget_exhausted:
        return "stuck_loop" if max_repeat_run(ep) >= 3 else "budget_exhausted"
    if unrecovered_errors(ep):
        return "unrecovered_tool_error"
    if not ep.final_exists:
        return "premature_finish"
    return "silent_wrong_output"
