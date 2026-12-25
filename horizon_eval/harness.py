from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .agents import ROSTER, Agent, ScriptedAgent
from .env import Environment
from .failures import classify
from .tasks import FAMILIES, Task
from .types import Episode, Step

BUDGET_FACTOR = 3  # step budget = factor * optimal + slack
BUDGET_SLACK = 10


def run_episode(task: Task, agent: Agent, fault_rate: float, trial: int) -> Episode:
    seed = f"{task.id}|{trial}"
    env = Environment(task, fault_rate, random.Random(f"faults|{seed}"),
                      BUDGET_FACTOR * task.optimal_steps + BUDGET_SLACK)
    agent.reset(task.prompt, seed)
    steps = []
    obs: str | None = None
    while not env.done and not env.out_of_budget:
        action = agent.act(obs)
        obs, kind = env.step(action)
        steps.append(Step(action, obs, kind))
    out = env.outcome()
    ep = Episode(
        task_id=task.id, family=task.family, horizon=task.horizon, trial=trial, agent=agent.name,
        fault_rate=fault_rate, steps=steps, finished=env.done, budget_exhausted=not env.done,
        success=out.success, milestones_hit=out.hit, milestones_total=out.total,
        violations=out.violations, final_exists=out.final_exists, optimal_steps=task.optimal_steps,
        tokens=agent.usage(),
    )
    ep.failure_mode = classify(ep)
    return ep


@dataclass
class ExperimentConfig:
    families: list[str]
    horizons: list[int]
    tasks_per_cell: int
    trials: int
    fault_rates: list[float]
    base_seed: str = "v1"


PRESETS = {
    "quick": ExperimentConfig(["pipeline", "hops"], [4, 8, 16], 5, 3, [0.0, 0.1]),
    "full": ExperimentConfig(["pipeline", "hops"], [4, 8, 16, 32, 64], 12, 5, [0.0, 0.05, 0.15]),
}

AgentFactory = Callable[[], Agent]


def default_agents() -> dict[str, AgentFactory]:
    return {n: (lambda n=n, p=p: ScriptedAgent(n, p)) for n, p in ROSTER.items()}


def run_experiment(cfg: ExperimentConfig, agents: dict[str, AgentFactory], out_dir: Path,
                   keep_per_mode: int = 3) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({
        "config": asdict(cfg),
        "agent_params": {n: asdict(p) for n, p in ROSTER.items() if n in agents},
    }, indent=1))
    rows: list[dict] = []
    kept: dict[tuple[str, str], int] = {}
    with open(out_dir / "trajectories.jsonl", "w") as traj:
        for fam in cfg.families:
            for h in cfg.horizons:
                for i in range(cfg.tasks_per_cell):
                    task = FAMILIES[fam](h, f"{cfg.base_seed}-{i}")
                    for name, make in agents.items():
                        agent = make()
                        for fr in cfg.fault_rates:
                            for t in range(cfg.trials):
                                ep = run_episode(task, agent, fr, t)
                                rows.append(ep.to_row())
                                key = (name, ep.failure_mode)
                                if not ep.success and kept.get(key, 0) < keep_per_mode:
                                    kept[key] = kept.get(key, 0) + 1
                                    traj.write(json.dumps({**ep.to_row(), "steps": ep.trajectory()}) + "\n")
            print(f"  done family={fam} ({len(rows)} episodes)")
    with open(out_dir / "results.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def load_rows(out_dir: Path) -> list[dict]:
    return [json.loads(ln) for ln in (out_dir / "results.jsonl").read_text().splitlines()]
