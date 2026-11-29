"""Policy step controls for Experiment 3 Pilot 2.

The caller evaluates KL for each fraction of a fixed optimizer proposal.
This module does not advance the optimizer or mutate model state.
"""
import math


def _kl(evaluate, fraction):
    value = float(evaluate(fraction))
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid policy KL")
    return value


def cap_step(evaluate, limit, refinements=12):
    """Return an accepted fraction and its KL, starting from a feasible zero."""
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("KL limit must be finite and nonnegative")
    stock = _kl(evaluate, 1.0)
    if stock <= limit:
        return 1.0, stock
    lower, upper = 0.0, 1.0
    accepted = _kl(evaluate, lower)
    if accepted > limit:
        raise ValueError("zero step exceeds KL limit")
    for _ in range(refinements):
        candidate = (lower + upper) / 2
        candidate_kl = _kl(evaluate, candidate)
        if candidate_kl <= limit:
            lower, accepted = candidate, candidate_kl
        else:
            upper = candidate
    return lower, accepted


def match_steps(small, large):
    """Return both accepted fractions and KLs, plus a skip reason if needed."""
    proposed = [_kl(small, 1.0), _kl(large, 1.0)]
    target = min(proposed)
    if target <= 1e-7:
        return (0.0, 0.0), (0.0, 0.0), "zero_target"
    results = [cap_step(evaluate, target) if value > target else (1.0, value)
               for evaluate, value in zip((small, large), proposed)]
    if abs(results[0][1] - results[1][1]) > max(1e-7, 0.05 * target):
        return (0.0, 0.0), (0.0, 0.0), "match_tolerance"
    return tuple(r[0] for r in results), tuple(r[1] for r in results), None
