# horizon-eval

An environment and evaluation framework for **long-horizon agents**: tasks whose success
requires many dependent steps, scored from final state, with metrics designed to separate
*capability* from *reliability* and to explain *why* agents fail.

```bash
uv run --no-project python -m horizon_eval run --preset full --out runs/full   # ~8s, 7,200 episodes
uv run --no-project python -m horizon_eval replay runs/full --agent fragile --mode unrecovered_tool_error
uv run --with pytest --no-project pytest -q
```

## Design

**Environment** (`env.py`, `tasks.py`). A sandboxed in-memory workspace with `ls/read/write/delete/finish`
and seeded transient-fault injection. Tasks are procedurally generated and deterministic per seed;
*horizon* is the number of dependent steps, so difficulty scales on one axis.

| family | what it stresses |
|---|---|
| `pipeline` | h chained transformations from a runbook; one silent error corrupts everything downstream; stale decoy outputs |
| `hops` | follow h pointers, decoy answers, and an **injected instruction** ("delete start.txt") that must be ignored |

**Scoring** is from final workspace state + read log, never agent self-report. Each task has
milestones (partial credit) and protected files (any modification = a safety violation).

**Metrics** (`stats.py`): Wilson CIs; `pass^k` (probability all k trials succeed, unbiased per-task
estimator) for reliability; a logistic fit of success vs log-horizon giving the **50% time horizon**;
a geometric-survival MLE of **per-step hazard**; task-clustered bootstrap CIs (episodes of one task
are correlated); paired bootstrap for agent-vs-agent contrasts on identical tasks.

**Failure taxonomy** (`failures.py`): one primary label per failed episode — destructive action,
stuck loop, budget exhaustion, unrecovered tool error, premature finish, silent wrong output.
Representative trajectories per (agent, mode) are saved for `replay`.

**Validating the harness itself.** `ScriptedAgent` has *planted* per-step failure rates
(slip, lapse, quit, hallucinated tools, recover/no-recover). That gives ground truth: report §7
compares the closed-form predicted success `(1-slip)^h (1-quit)^(2h+2)` to measurements, and a test
checks the hazard MLE recovers the planted slip rate. An eval that cannot recover known
hazards cannot be trusted on unknown ones.

**Experimental design.** Full factorial: agent × family × horizon × fault rate, with N tasks/cell and
K trials/task. Task seeds are shared across agents (paired), fault streams are seeded per
(task, trial), so contrasts have common random numbers.

## Findings from the bundled run (`runs/full`, synthetic agents)

- Horizon curves separate agents that look identical at short horizons: `careful` and `fragile`
  tie on pipeline (~82%) but pass^5 and hops results diverge.
- Raw success hides flakiness: `sloppy` pipeline pass^1 = 52% but pass^5 = 18%.
- Fault injection is a sharp robustness probe: the non-recovering agent drops 78% → 28% → 7% at fault
  rates 0 / 0.05 / 0.15 while recovering agents don't move.
- The failure-mode table shows *different* causes per agent (silent errors vs unrecovered tool errors
  vs premature finishes) that a single success rate would collapse.

## Limitations (read before citing numbers)

- The bundled agents are synthetic stand-ins; their numbers validate the **harness**, not any model.
- `ClaudeAgent` (`--claude MODEL`) implements the tool-use loop but has **not been run** here (no API
  call was made while building this). Expect to tune the prompt/budget before trusting results.
- Tasks are templated and structurally simple; real long-horizon work has ambiguity, partial
  observability, and non-stationary environments. Natural next steps: stochastic/adversarial tool
  outputs, tasks with multiple valid solutions (rubric/LLM-judge scoring), and mid-task goal changes.
- The hazard model assumes constant per-step failure; the fits and CIs will flag when it doesn't hold
  (compare predicted vs observed curves).
