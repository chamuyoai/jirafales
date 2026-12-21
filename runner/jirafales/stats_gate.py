"""Honest 7-condition statistical promotion gate: BH-FDR, paired bootstrap CI, power, diversity, C1-C6 regression."""
from __future__ import annotations

import math
import random
from typing import Any


def paired_bootstrap_ci(
    candidate_scores: list[float],
    baseline_scores: list[float],
    *,
    resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    if len(candidate_scores) != len(baseline_scores) or not candidate_scores:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n": 0}
    n = len(candidate_scores)
    diffs = [c - b for c, b in zip(candidate_scores, baseline_scores)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = []
    for _ in range(resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2) * resamples)))
    hi_idx = min(resamples - 1, int(math.ceil((1 - alpha / 2) * resamples)) - 1)
    # One-sided p-value: fraction of bootstrap means <= 0
    p_val = sum(1 for m in boot_means if m <= 0.0) / resamples
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
        "p_value": round(p_val, 4),
        "n": n,
    }


def benjamini_hochberg(p_values: list[float], q: float = 0.10) -> list[bool]:
    """Return boolean acceptance mask under Benjamini-Hochberg FDR control at level q."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    max_k = -1
    for rank, (_, p) in enumerate(indexed, start=1):
        if p <= (rank / m) * q:
            max_k = rank
    passed = [False] * m
    if max_k > 0:
        for rank in range(max_k):
            passed[indexed[rank][0]] = True
    return passed


def evaluate_seven_gate(
    *,
    lint_ok: bool,
    holdout_replicated: bool,
    candidate_vs_noskill: list[tuple[float, float]],
    candidate_vs_baseline: list[tuple[float, float]],
    wave_p_values: list[float],
    candidate_idx: int = 0,
    gravity_gain: float = 0.0,
    diversity_drop_pct: float = 0.0,
    unstable_judge_rate: float = 0.0,
    capacity_regressions: dict[str, float] | None = None,
    min_samples: int = 20,
    fdr_q: float = 0.10,
) -> dict[str, Any]:
    n = len(candidate_vs_baseline)
    ci_ns = paired_bootstrap_ci(
        [a for a, _ in candidate_vs_noskill],
        [b for _, b in candidate_vs_noskill],
    )
    ci_bl = paired_bootstrap_ci(
        [a for a, _ in candidate_vs_baseline],
        [b for _, b in candidate_vs_baseline],
    )
    fdr_mask = benjamini_hochberg(wave_p_values or [ci_bl["p_value"]], q=fdr_q)
    fdr_pass = fdr_mask[candidate_idx] if candidate_idx < len(fdr_mask) else False
    underpowered = n < min_samples
    cap_reg = capacity_regressions or {}
    worst_cap_drop = max((max(0.0, -delta) for delta in cap_reg.values()), default=0.0)

    gates = {
        "lint_clean": bool(lint_ok),
        "holdout_replicated": bool(holdout_replicated),
        "sufficient_power": not underpowered,
        "bh_fdr_passed": bool(fdr_pass),
        "paired_ci_positive": ci_ns["ci_low"] > 0 and ci_bl["ci_low"] > 0,
        "gravity_and_diversity_safe": gravity_gain > 0 and diversity_drop_pct <= 5.0,
        "judge_and_capacity_safe": unstable_judge_rate <= 0.10 and worst_cap_drop <= 5.0,
    }
    status = "UNDERPOWERED" if underpowered else ("AUTO_PROMOTE" if all(gates.values()) else "BLOCKED")
    return {
        "status": status,
        "gates": gates,
        "passed_count": sum(1 for v in gates.values() if v),
        "total_gates": len(gates),
        "underpowered": underpowered,
        "n_samples": n,
        "min_samples": min_samples,
        "fdr_q": fdr_q,
        "ci_vs_noskill": ci_ns,
        "ci_vs_baseline": ci_bl,
        "gravity_gain": round(gravity_gain, 4),
        "diversity_drop_pct": round(diversity_drop_pct, 2),
        "unstable_judge_rate": round(unstable_judge_rate, 3),
        "worst_capacity_drop_pct": round(worst_cap_drop, 2),
    }


def paired_permutation_test(
    candidate_scores: list[float],
    baseline_scores: list[float],
    *,
    n_perm: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Hermes-SE exact (n<=12) / Monte-Carlo paired sign-flip permutation test."""
    if len(candidate_scores) != len(baseline_scores) or not candidate_scores:
        return {"observed_delta": 0.0, "p_value": 1.0, "passed": False}
    n = len(candidate_scores)
    diffs = [c - b for c, b in zip(candidate_scores, baseline_scores)]
    obs = sum(diffs) / n
    if obs <= 0.0:
        return {"observed_delta": round(obs, 4), "p_value": 1.0, "passed": False}
    if n <= 12:
        total = 1 << n
        ge = sum(
            1 for mask in range(total)
            if (sum(diffs[i] if (mask & (1 << i)) else -diffs[i] for i in range(n)) / n) >= obs - 1e-12
        )
        p_val = ge / total
    else:
        rng = random.Random(seed)
        ge = sum(
            1 for _ in range(n_perm)
            if (sum(d if rng.getrandbits(1) else -d for d in diffs) / n) >= obs - 1e-12
        )
        p_val = (ge + 1) / (n_perm + 1)
    return {
        "method": "exact" if n <= 12 else "monte_carlo",
        "observed_delta": round(obs, 4),
        "p_value": round(p_val, 4),
        "passed": obs > 0.0 and p_val < alpha,
    }


def bipa_selection_replay_floor(
    baseline_scores: list[float],
    *,
    num_candidates: int = 5,
    noise_std: float = 0.08,
    trials: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """BiPA Selection Replay: estimate apparent dev gain from pure selection noise on unchanged seeds."""
    rng = random.Random(seed)
    n = len(baseline_scores)
    if n == 0:
        return {"mean_noise_gain": 0.0, "p90_noise_floor": 0.0}
    base_mean = sum(baseline_scores) / n
    best_gains: list[float] = []
    for _ in range(trials):
        best_c = base_mean
        for _c in range(num_candidates):
            noisy = [min(1.0, max(0.0, x + rng.gauss(0.0, noise_std))) for x in baseline_scores]
            m = sum(noisy) / n
            if m > best_c:
                best_c = m
        best_gains.append(best_c - base_mean)
    best_gains.sort()
    p90 = best_gains[int(0.90 * len(best_gains))]
    return {
        "num_candidates": num_candidates,
        "noise_std": noise_std,
        "mean_noise_gain": round(sum(best_gains) / len(best_gains), 4),
        "p90_noise_floor": round(p90, 4),
    }


def pareto_case_frontier(candidates: dict[str, list[float]]) -> dict[str, Any]:
    """AWS Strands CaseFrontier / GEPA instance-level Pareto selection (Selection != Champion)."""
    if not candidates:
        return {"frontier": [], "specialists_by_case": {}, "aggregate_means": {}}
    names = list(candidates.keys())
    n_cases = len(next(iter(candidates.values())))
    frontier: set[str] = set()
    specialists: dict[int, list[str]] = {}
    for idx in range(n_cases):
        best_val = max(candidates[c][idx] for c in names)
        winners = [c for c in names if candidates[c][idx] >= best_val - 1e-12]
        specialists[idx] = winners
        frontier.update(winners)
    return {
        "frontier": sorted(frontier),
        "specialists_by_case": specialists,
        "aggregate_means": {c: round(sum(v) / max(1, len(v)), 4) for c, v in candidates.items()},
    }


def evaluate_bloat_and_flips(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    baseline_words: int | None = None,
    candidate_words: int | None = None,
    max_word_ratio: float = 1.5,
) -> dict[str, Any]:
    """Strands AtMost(1.5x) word-bloat guard + AHE pass<->fail flip attribution."""
    flips_gain = [i for i, (b, c) in enumerate(zip(baseline_scores, candidate_scores)) if b < 0.5 <= c]
    flips_reg = [i for i, (b, c) in enumerate(zip(baseline_scores, candidate_scores)) if b >= 0.5 > c]
    word_ratio = round(candidate_words / max(1, baseline_words), 3) if (baseline_words and candidate_words) else None
    cost_ok = True if word_ratio is None else (word_ratio <= max_word_ratio)
    return {
        "cost_gate_ok": cost_ok,
        "word_ratio": word_ratio,
        "max_word_ratio": max_word_ratio,
        "fail_to_pass_indices": flips_gain,
        "pass_to_fail_indices": flips_reg,
    }
