"""Policy step controls for Experiment 3 Pilot 2.

The caller evaluates KL for each fraction of a fixed optimizer proposal.
This module does not advance the optimizer or mutate model state.
"""
import math


class KLMatchError(ValueError):
    """The available proposal scales cannot meet the required KL tolerance."""


def _kl(evaluate, fraction):
    try:
        value = float(evaluate(fraction))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid policy KL") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid policy KL")
    return value


def cap_step(evaluate, limit, refinements=12):
    """Return a feasible fraction and KL; raise if the update must be skipped.

    For an over-cap proposal, the accepted KL must also reach the design's
    matching tolerance. The caller must preserve optimizer state on failure.
    """
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("KL limit must be finite and nonnegative")
    if not isinstance(refinements, int) or not 0 <= refinements <= 12:
        raise ValueError("KL refinement count must be between 0 and 12")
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
    if abs(accepted - limit) > max(1e-7, 0.05 * limit):
        raise KLMatchError("KL target not reached within tolerance")
    return lower, accepted


def match_steps(small, large):
    """Return both accepted fractions and KLs, plus a skip reason if needed."""
    try:
        proposed = [_kl(small, 1.0), _kl(large, 1.0)]
    except ValueError:
        return (0.0, 0.0), (0.0, 0.0), "invalid_kl"
    target = min(proposed)
    if target == 0.0:
        return (0.0, 0.0), (0.0, 0.0), "zero_target"
    try:
        results = [cap_step(evaluate, target) if value > target else (1.0, value)
                   for evaluate, value in zip((small, large), proposed)]
    except KLMatchError:
        return (0.0, 0.0), (0.0, 0.0), "match_tolerance"
    except ValueError:
        return (0.0, 0.0), (0.0, 0.0), "invalid_kl"
    if any(fraction == 0.0 for fraction, _ in results):
        return (0.0, 0.0), (0.0, 0.0), "zero_update"
    if abs(results[0][1] - results[1][1]) > max(1e-7, 0.05 * target):
        return (0.0, 0.0), (0.0, 0.0), "match_tolerance"
    return tuple(r[0] for r in results), tuple(r[1] for r in results), None
