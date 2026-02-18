from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BootstrapResult:
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value: float


def paired_bootstrap(
    baseline: list[float],
    candidate: list[float],
    num_samples: int,
    seed: int,
) -> BootstrapResult:
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate lists must have equal length")
    if len(baseline) == 0:
        return BootstrapResult(delta_mean=float("nan"), ci_low=float("nan"), ci_high=float("nan"), p_value=float("nan"))

    baseline_arr = np.array(baseline, dtype=np.float64)
    candidate_arr = np.array(candidate, dtype=np.float64)
    deltas = baseline_arr - candidate_arr

    rng = np.random.default_rng(seed)
    sampled_means = np.empty(num_samples, dtype=np.float64)
    n = len(deltas)
    for i in range(num_samples):
        idx = rng.integers(0, n, size=n)
        sampled_means[i] = float(np.mean(deltas[idx]))

    ci_low, ci_high = np.percentile(sampled_means, [2.5, 97.5])
    p_value = float(np.mean(sampled_means <= 0.0))
    return BootstrapResult(
        delta_mean=float(np.mean(deltas)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_value,
    )
