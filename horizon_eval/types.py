from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Action:
    tool: str
    args: dict[str, str] = field(default_factory=dict)


@dataclass
class Step:
    action: Action
    observation: str
    kind: str  # none | transient | invalid | tool


@dataclass
class Episode:
    task_id: str
    family: str
    horizon: int
    trial: int
    agent: str
    fault_rate: float
    steps: list[Step]
    finished: bool
    budget_exhausted: bool
    success: bool
    milestones_hit: int
    milestones_total: int
    violations: list[str]
    final_exists: bool
    optimal_steps: int
    failure_mode: str = ""
    tokens: int = 0

    def to_row(self) -> dict:
        """Flat JSON-serializable summary; drops the raw trajectory."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "horizon": self.horizon,
            "trial": self.trial,
            "agent": self.agent,
            "fault_rate": self.fault_rate,
            "n_steps": len(self.steps),
            "finished": self.finished,
            "budget_exhausted": self.budget_exhausted,
            "success": self.success,
            "milestones_hit": self.milestones_hit,
            "milestones_total": self.milestones_total,
            "violations": self.violations,
            "optimal_steps": self.optimal_steps,
            "failure_mode": self.failure_mode,
            "tokens": self.tokens,
        }

    def trajectory(self) -> list[dict]:
        return [
            {"tool": s.action.tool, "args": {k: v[:80] for k, v in s.action.args.items()},
             "obs": s.observation[:120], "kind": s.kind}
            for s in self.steps
        ]
