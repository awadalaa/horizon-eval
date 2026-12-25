"""Small stdlib-only statistics toolkit for agent evals."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Callable, Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pass_hat_k(c: int, n: int, k: int) -> float:
    """Unbiased estimate that k i.i.d. trials ALL succeed, given c/n observed (tau-bench pass^k)."""
    return math.comb(c, k) / math.comb(n, k) if n >= k else float("nan")


def pass_hat_k_over_tasks(rows: Sequence[dict], k: int) -> float:
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r["success"])
    vals = [pass_hat_k(sum(v), len(v), k) for v in by_task.values() if len(v) >= k]
    return sum(vals) / len(vals) if vals else float("nan")


def fit_logistic(xs: Sequence[float], ys: Sequence[int], iters: int = 60) -> tuple[float, float] | None:
    """Newton fit of P(y=1)=sigmoid(a+b*x) with a tiny ridge. None if degenerate."""
    if len(set(ys)) < 2:
        return None
    a = b = 0.0
    for _ in range(iters):
        g = [0.0, 0.0]
        H = [[1e-6, 0.0], [0.0, 1e-6]]
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-max(-30, min(30, a + b * x))))
            w = p * (1 - p) + 1e-9
            g[0] += y - p
            g[1] += (y - p) * x
            H[0][0] += w
            H[0][1] += w * x
            H[1][0] += w * x
            H[1][1] += w * x * x
        det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
        if abs(det) < 1e-12:
            return None
        da = (H[1][1] * g[0] - H[0][1] * g[1]) / det
        db = (-H[1][0] * g[0] + H[0][0] * g[1]) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-8:
            break
    return a, b


def horizon50(horizons: Sequence[int], successes: Sequence[bool]) -> float | None:
    """Task length at which P(success)=50%, from a logistic fit on log(horizon). None if undefined."""
    fit = fit_logistic([math.log(h) for h in horizons], [int(s) for s in successes])
    if fit is None or fit[1] >= 0:
        return None
    z = -fit[0] / fit[1]
    return math.exp(z) if z < 14 else None  # beyond ~1e6 steps: unidentifiable


def fit_hazard(horizons: Sequence[int], successes: Sequence[bool]) -> float:
    """MLE per-horizon-unit failure probability under S(h) = (1-lambda)^h (concave in log q; ternary search)."""
    def ll(t: float) -> float:
        tot = 0.0
        for h, s in zip(horizons, successes):
            tot += h * t if s else math.log(max(1e-300, 1 - math.exp(h * t)))
        return tot

    lo, hi = -6.0, -1e-9
    for _ in range(80):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (m1, hi) if ll(m1) < ll(m2) else (lo, m2)
    return 1 - math.exp((lo + hi) / 2)


def cluster_bootstrap(rows: Sequence[dict], stat: Callable[[list[dict]], float | None],
                      b: int = 300, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile CI, resampling whole tasks (episodes of a task are correlated)."""
    clusters: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        clusters[r["task_id"]].append(r)
    keys = list(clusters)
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in clusters[k]]
        v = stat(sample)
        if v is not None and not math.isnan(v):
            vals.append(v)
    if len(vals) < b // 2:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def paired_diff(rows_a: Sequence[dict], rows_b: Sequence[dict], b: int = 1000,
                seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Mean per-task success difference A-B on shared tasks, with paired bootstrap CI."""
    def per_task(rows: Sequence[dict]) -> dict[str, float]:
        acc: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            acc[r["task_id"]].append(r["success"])
        return {k: sum(v) / len(v) for k, v in acc.items()}

    pa, pb = per_task(rows_a), per_task(rows_b)
    diffs = [pa[k] - pb[k] for k in pa if k in pb]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(b))
    return sum(diffs) / len(diffs), (means[int(0.025 * b)], means[int(0.975 * b)])
