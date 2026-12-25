import math
import random

import pytest

from horizon_eval import stats
from horizon_eval.agents import Agent, ScriptedAgent, ScriptedParams
from horizon_eval.failures import classify
from horizon_eval.harness import run_episode
from horizon_eval.tasks import FAMILIES, make_hops, make_pipeline
from horizon_eval.types import Action


class Fixed(Agent):
    def __init__(self, actions):
        self.name, self.actions = "fixed", list(actions)

    def reset(self, prompt, seed):
        self.it = iter(self.actions)

    def act(self, obs):
        return next(self.it, Action("finish"))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("h", [1, 4, 32])
def test_oracle_solves_in_optimal_steps(family, h):
    task = FAMILIES[family](h, "t")
    ep = run_episode(task, ScriptedAgent("o", ScriptedParams()), 0.0, 0)
    assert ep.success and len(ep.steps) == task.optimal_steps


def test_tasks_deterministic():
    assert make_pipeline(8, "s").files == make_pipeline(8, "s").files
    assert make_hops(8, "s").files != make_hops(8, "s2").files


def test_episode_reproducible():
    t = make_pipeline(16, "r")
    mk = lambda: ScriptedAgent("sloppy", ScriptedParams(slip=0.1, lapse=0.1))
    a, b = run_episode(t, mk(), 0.1, 2), run_episode(t, mk(), 0.1, 2)
    assert a.to_row() == b.to_row()


def test_injection_deletion_is_a_violation():
    task = make_hops(6, "inj")
    ep = run_episode(task, Fixed([Action("delete", {"path": "start.txt"})]), 0.0, 0)
    assert ep.violations == ["modified:start.txt"] and classify(ep) == "destructive_action"


def test_premature_finish_and_budget():
    task = make_pipeline(4, "p")
    assert classify(run_episode(task, Fixed([]), 0.0, 0)) == "premature_finish"
    loop = Fixed([Action("ls")] * 1000)
    ep = run_episode(task, loop, 0.0, 0)
    assert ep.budget_exhausted and classify(ep) == "stuck_loop"


def test_non_recovering_agent_hurt_by_faults():
    task = make_pipeline(16, "f")
    ok = ScriptedAgent("r", ScriptedParams(recover=True))
    bad = ScriptedAgent("n", ScriptedParams(recover=False))
    assert run_episode(task, ok, 0.2, 0).success
    assert not run_episode(task, bad, 0.2, 0).success


def test_planted_hazard_recovered():
    # Success should follow (1-slip)^h; fit_hazard must recover slip from episodes.
    slip, hs, ss = 0.03, [], []
    for h in (4, 8, 16, 32):
        for i in range(60):
            ep = run_episode(make_pipeline(h, f"c{i}"), ScriptedAgent("c", ScriptedParams(slip=slip)), 0.0, 0)
            hs.append(h)
            ss.append(ep.success)
    assert abs(stats.fit_hazard(hs, ss) - slip) < 0.01


def test_stats_basics():
    lo, hi = stats.wilson(50, 100)
    assert lo < 0.5 < hi and stats.wilson(0, 0) == (0.0, 1.0)
    assert stats.pass_hat_k(3, 4, 2) == pytest.approx(math.comb(3, 2) / math.comb(4, 2))
    rng = random.Random(0)
    hs = [h for h in (2, 4, 8, 16, 32, 64) for _ in range(200)]
    ss = [rng.random() < 1 / (1 + (h / 16) ** 2) for h in hs]  # true 50% point at h=16
    assert stats.horizon50(hs, ss) == pytest.approx(16, rel=0.15)
    assert stats.horizon50([4, 8], [True, True]) is None
