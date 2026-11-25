"""Statistics for the evaluation runner: bootstrap confidence intervals, paired bootstrap, McNemar. numpy only.

The unit of resampling is the SCENARIO (an item is one scenario with its outcome for one arm): scenarios are drawn with
replacement, so the interval reflects which scenarios happened to be in the dataset. A paired comparison of two arms
resamples the SAME scenarios for both arms, so the difference keeps the pairing.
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


def bootstrap_mean(
    values: Sequence[Optional[float]], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA
) -> dict[str, Optional[float]]:
    """Mean of `values` (None entries are ignored) with a percentile bootstrap CI over scenarios.
    n == 0 gives None everywhere; n == 1 a degenerate interval (lo == hi == the value)."""
    x = _clean(values)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    mean = float(x.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "lo": mean, "hi": mean}
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    lo, hi = _percentile_ci(x[idx].mean(axis=1), alpha)
    return {"n": n, "mean": mean, "lo": lo, "hi": hi}


def paired_bootstrap(
    a: Sequence[Optional[float]], b: Sequence[Optional[float]], n_boot: int = N_BOOT, seed: int = SEED,
    alpha: float = ALPHA,
) -> dict[str, Optional[float]]:
    """Mean of (a - b) over the scenarios where both have a value, with a paired bootstrap CI. `a` and `b` are aligned
    (index i = the same scenario). The difference is significant at `alpha` when the interval excludes 0."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "diff": None, "lo": None, "hi": None, "excludes_zero": None}
    d = np.array([float(x) - float(y) for x, y in pairs], dtype=float)
    diff = float(d.mean())
    if n == 1:
        return {"n": 1, "diff": diff, "lo": diff, "hi": diff, "excludes_zero": diff != 0}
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


def sd(values: Sequence[float]) -> Optional[float]:
    """Sample standard deviation (None for fewer than 2 values)."""
    x = _clean(values)
    return float(x.std(ddof=1)) if len(x) > 1 else None
