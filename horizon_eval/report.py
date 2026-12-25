from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from . import stats
from .failures import MODES


def _pct(x: float) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.0f}%"


def _rate(rows: list[dict]) -> str:
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = stats.wilson(k, n)
    return f"{_pct(k / n)} [{_pct(lo)}–{_pct(hi)}]" if n else "n/a"


def _table(header: list[str], body: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _ci(ci: tuple[float, float] | None, fmt: str = "{:.1f}") -> str:
    return "n/a" if ci is None else f"[{fmt.format(ci[0])}–{fmt.format(ci[1])}]"


def _group(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def build_report(rows: list[dict], meta: dict) -> str:
    cfg = meta["config"]
    agents = sorted({r["agent"] for r in rows}, key=lambda a: -sum(r["success"] for r in rows if r["agent"] == a))
    clean = min(cfg["fault_rates"])
    max_k = cfg["trials"]
    parts = [
        "# Long-horizon agent evaluation report\n",
        f"{len(rows)} episodes · families {cfg['families']} · horizons {cfg['horizons']} · "
        f"{cfg['tasks_per_cell']} tasks/cell × {cfg['trials']} trials · fault rates {cfg['fault_rates']}\n",
        "All intervals are 95%: Wilson for rates, task-clustered bootstrap for fitted quantities "
        "(episodes of one task are correlated, so resampling episodes would be overconfident).\n",
    ]

    # 1. leaderboard
    body = []
    for fam in cfg["families"]:
        for a in agents:
            rs = [r for r in rows if r["agent"] == a and r["family"] == fam and r["fault_rate"] == clean]
            if not rs:
                continue
            hs, ss = [r["horizon"] for r in rs], [r["success"] for r in rs]
            h50 = stats.horizon50(hs, ss)
            h50_ci = stats.cluster_bootstrap(rs, lambda x: stats.horizon50([r["horizon"] for r in x], [r["success"] for r in x]))
            haz = stats.fit_hazard(hs, ss)
            haz_ci = stats.cluster_bootstrap(rs, lambda x: stats.fit_hazard([r["horizon"] for r in x], [r["success"] for r in x]))
            prog = sum(r["milestones_hit"] / r["milestones_total"] for r in rs) / len(rs)
            body.append([
                fam, a, _rate(rs), _pct(prog),
                " / ".join(_pct(stats.pass_hat_k_over_tasks(rs, k)) for k in (1, max(1, max_k // 2), max_k)),
                "n/a" if h50 is None else f"{h50:.0f} {_ci(h50_ci, '{:.0f}')}",
                f"{100 * haz:.2f}% {_ci(haz_ci and (100 * haz_ci[0], 100 * haz_ci[1]), '{:.2f}')}",
            ])
    ks = f"1 / {max(1, max_k // 2)} / {max_k}"
    parts += [f"## 1. Leaderboard (fault rate {clean})\n",
              _table(["family", "agent", "success", "milestone progress", f"pass^k (k={ks})",
                      "50% horizon", "per-step hazard"], body),
              "\n*50% horizon*: task length where fitted P(success)=50%. *Hazard*: MLE per-step failure "
              "probability assuming S(h)=(1-λ)^h. *pass^k*: probability all k trials succeed - "
              "the reliability metric (high pass^1 with low pass^k means a flaky agent).\n"]

    # 2. horizon curves
    for fam in cfg["families"]:
        body = [[a] + [_pct(sum(r["success"] for r in rs) / len(rs)) if (rs := [x for x in rows if x["agent"] == a and x["family"] == fam and x["horizon"] == h and x["fault_rate"] == clean]) else "-"
                       for h in cfg["horizons"]] for a in agents]
        parts += [f"## 2. Success vs horizon - {fam} (fault rate {clean})\n",
                  _table(["agent"] + [f"h={h}" for h in cfg["horizons"]], body), ""]

    # 3. fault sensitivity
    body = []
    for a in agents:
        row = [a]
        for fr in cfg["fault_rates"]:
            rs = [r for r in rows if r["agent"] == a and r["fault_rate"] == fr]
            row.append(_rate(rs))
        body.append(row)
    parts += ["## 3. Robustness to injected transient tool failures\n",
              _table(["agent"] + [f"fault={fr}" for fr in cfg["fault_rates"]], body),
              "\nRecovering agents are unaffected: a retry costs steps but not correctness, and the step budget "
              "absorbs it. Non-recovering agents collapse, since each extra step is another chance to hit an unhandled error.\n"]

    # 4. failure modes
    body = []
    for a in agents:
        fails = [r for r in rows if r["agent"] == a and not r["success"]]
        c = Counter(r["failure_mode"] for r in fails)
        body.append([a, str(len(fails))] + [str(c.get(m, 0)) for m in MODES[1:]])
    parts += ["## 4. Failure-mode breakdown (all conditions; counts of failed episodes)\n",
              _table(["agent", "failures"] + MODES[1:], body), ""]

    # 5. efficiency
    body = []
    for a in agents:
        ok = [r for r in rows if r["agent"] == a and r["success"]]
        eff = sum(r["optimal_steps"] / r["n_steps"] for r in ok) / len(ok) if ok else float("nan")
        body.append([a, _pct(eff), str(sum(r["tokens"] for r in rows if r["agent"] == a))])
    parts += ["## 5. Efficiency (successful episodes)\n",
              _table(["agent", "step efficiency (optimal/actual)", "total tokens"], body), ""]

    # 6. paired comparison
    ref = agents[0]
    body = []
    for a in agents[1:]:
        ra = [r for r in rows if r["agent"] == ref and r["fault_rate"] == clean]
        rb = [r for r in rows if r["agent"] == a and r["fault_rate"] == clean]
        d, (lo, hi) = stats.paired_diff(ra, rb)
        body.append([f"{ref} − {a}", f"{100 * d:+.1f} pp", f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"])
    parts += [f"## 6. Paired comparison vs `{ref}` (same tasks, fault rate {clean})\n",
              _table(["contrast", "Δ success", "95% CI"], body), ""]

    # 7. calibration of the harness itself
    params = meta.get("agent_params", {})
    body = []
    for a, p in params.items():
        for h in cfg["horizons"]:
            rs = [r for r in rows if r["agent"] == a and r["family"] == "pipeline" and r["horizon"] == h and r["fault_rate"] == 0.0]
            if not rs:
                continue
            pred = ((1 - p["slip"]) * (1 - p["quit"]) ** 2) ** h * (1 - p["quit"]) ** 2
            k, n = sum(r["success"] for r in rs), len(rs)
            lo, hi = stats.wilson(k, n)
            body.append([a, str(h), _pct(pred), _pct(k / n), "yes" if lo <= pred <= hi else "NO"])
    if body:
        parts += ["## 7. Harness validation: planted vs measured (pipeline, fault rate 0)\n",
                  "Scripted agents have known per-step failure rates, so the closed-form success probability "
                  "(1-slip)^h·(1-quit)^(2h+2) is a ground truth the measurements must match. "
                  "(Ignores lapse/halluc extra steps, which slightly lower quit-exposure accuracy.)\n",
                  _table(["agent", "h", "predicted", "observed", "pred in Wilson CI"], body), ""]
    return "\n".join(parts)


def write_report(out_dir: Path) -> Path:
    from .harness import load_rows

    rows = load_rows(out_dir)
    meta = json.loads((out_dir / "config.json").read_text())
    path = out_dir / "report.md"
    path.write_text(build_report(rows, meta))
    return path
