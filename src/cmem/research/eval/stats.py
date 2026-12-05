"""Statistics for the evaluation runner: bootstrap confidence intervals, paired bootstrap, McNemar. numpy only.

The unit of resampling is the SCENARIO (an item is one scenario with its outcome for one arm): scenarios are drawn with
replacement, so the interval reflects which scenarios happened to be in the dataset. A paired comparison of two arms
resamples the SAME scenarios for both arms, so the difference keeps the pairing.

For QA benchmarks many questions share one conversation and are therefore correlated. Pass `clusters` (one label per
value, e.g. the conversation id) to resample whole clusters instead of single values (a cluster bootstrap); the
statistic is then the mean over all values of the resampled clusters.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

N_BOOT = 2000
SEED = 20240607  # fixed: the same data always gives the same intervals
ALPHA = 0.05


def _clean(values: Sequence[Optional[float]]) -> np.ndarray:
    return np.array([float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _percentile_ci(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _cluster_stats(values: Sequence[Optional[float]], clusters: Sequence[object]) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster (sum, count) of the non-None values; clusters without a value are dropped."""
    sums: dict[object, float] = {}
    counts: dict[object, int] = {}
    for v, c in zip(values, clusters):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        sums[c] = sums.get(c, 0.0) + float(v)
        counts[c] = counts.get(c, 0) + 1
    keys = list(sums)
    return np.array([sums[k] for k in keys]), np.array([counts[k] for k in keys], dtype=float)


def _cluster_resample(sums: np.ndarray, counts: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    idx = _rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def bootstrap_mean(
    values: Sequence[Optional[float]], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA,
    clusters: Optional[Sequence[object]] = None,
) -> dict[str, Optional[float]]:
    """Mean of `values` (None entries are ignored) with a percentile bootstrap CI over scenarios (or, with `clusters`,
    over clusters). n == 0 gives None everywhere; a single scenario / cluster a degenerate interval (lo == hi == mean)."""
    if clusters is not None:
        sums, counts = _cluster_stats(values, clusters)
        n = int(counts.sum())
        if n == 0:
            return {"n": 0, "mean": None, "lo": None, "hi": None}
        mean = float(sums.sum() / counts.sum())
        if len(sums) == 1:
            return {"n": n, "mean": mean, "lo": None, "hi": None}  # one cluster: no interval
        lo, hi = _percentile_ci(_cluster_resample(sums, counts, n_boot, seed), alpha)
        return {"n": n, "mean": mean, "lo": lo, "hi": hi}
    x = _clean(values)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    mean = float(x.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "lo": None, "hi": None}  # one item: no interval
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    lo, hi = _percentile_ci(x[idx].mean(axis=1), alpha)
    return {"n": n, "mean": mean, "lo": lo, "hi": hi}


def bootstrap_ratio(
    num: Sequence[Optional[float]], den: Sequence[Optional[float]], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA,
) -> dict[str, Optional[float]]:
    """Pooled ratio sum(num) / sum(den) over scenarios (e.g. unnecessary blocks / all blocks), with a bootstrap CI that
    resamples scenarios. Scenarios with a None numerator or denominator are ignored; `den_total` is the pooled
    denominator (None ratio when it is 0: nothing to take a share of)."""
    pairs = [(float(a), float(b)) for a, b in zip(num, den) if a is not None and b is not None]
    total = sum(b for _, b in pairs)
    if not pairs or total == 0:
        return {"n": len(pairs), "mean": None, "lo": None, "hi": None, "den_total": total}
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    mean = float(a.sum() / b.sum())
    if len(pairs) == 1:
        return {"n": 1, "mean": mean, "lo": None, "hi": None, "den_total": total}
    idx = _rng(seed).integers(0, len(pairs), size=(n_boot, len(pairs)))
    den_s = b[idx].sum(axis=1)
    ok = den_s > 0  # a resample that drew only scenarios without blocks has no ratio
    lo, hi = _percentile_ci(a[idx].sum(axis=1)[ok] / den_s[ok], alpha)
    return {"n": len(pairs), "mean": mean, "lo": lo, "hi": hi, "den_total": total}


def paired_bootstrap(
    a: Sequence[Optional[float]], b: Sequence[Optional[float]], n_boot: int = N_BOOT, seed: int = SEED,
    alpha: float = ALPHA, clusters: Optional[Sequence[object]] = None,
) -> dict[str, Optional[float]]:
    """Mean of (a - b) over the scenarios where both have a value, with a paired bootstrap CI. `a` and `b` are aligned
    (index i = the same scenario; `clusters[i]` its cluster for a cluster bootstrap). The difference is significant at
    `alpha` when the interval excludes 0."""
    keep = [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    pairs = [(a[i], b[i]) for i in keep]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "diff": None, "lo": None, "hi": None, "excludes_zero": None}
    d = np.array([float(x) - float(y) for x, y in pairs], dtype=float)
    diff = float(d.mean())
    if clusters is not None:
        sums, counts = _cluster_stats(list(d), [clusters[i] for i in keep])
        if len(sums) == 1:
            return {"n": n, "diff": diff, "lo": None, "hi": None, "excludes_zero": False}  # one cluster: not testable
        lo, hi = _percentile_ci(_cluster_resample(sums, counts, n_boot, seed), alpha)
        return {"n": n, "diff": diff, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
    if n == 1:
        return {"n": 1, "diff": diff, "lo": None, "hi": None, "excludes_zero": False}
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    lo, hi = _percentile_ci(d[idx].mean(axis=1), alpha)
    return {"n": n, "diff": diff, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}


def mcnemar(a: Sequence[Optional[bool]], b: Sequence[Optional[bool]]) -> dict[str, Optional[float]]:
    """Exact McNemar test (two-sided binomial on the discordant pairs) for two binary outcomes on the same scenarios.
    `only_a` = a succeeded and b did not, `only_b` the reverse; concordant pairs carry no information.
    p = 1.0 when there are no discordant pairs."""
    pairs = [(bool(x), bool(y)) for x, y in zip(a, b) if x is not None and y is not None]
    only_a = sum(x and not y for x, y in pairs)
    only_b = sum(y and not x for x, y in pairs)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        p = min(1.0, 2 * tail)
    return {"n": len(pairs), "only_a": only_a, "only_b": only_b, "p": p}


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order of the input. With the p-values sorted ascending p(1) <= ... <= p(m):
    adjusted p(i) = max over j <= i of min(1, (m - j + 1) * p(j)) (step-down, so the adjusted values are monotone). Controls the
    family-wise error rate at alpha for any dependence between the tests. Example: [0.01, 0.04, 0.03, 0.005] -> [0.03, 0.06, 0.06, 0.02]."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def sd(values: Sequence[float]) -> Optional[float]:
    """Sample standard deviation (None for fewer than 2 values)."""
    x = _clean(values)
    return float(x.std(ddof=1)) if len(x) > 1 else None
