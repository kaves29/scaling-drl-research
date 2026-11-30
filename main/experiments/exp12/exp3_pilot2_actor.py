"""Commit controlled Pilot 2 actor proposals without mutating optimizer state."""
import math

import jax


def commit_actor(original, proposal, fraction, *, skip):
    """Commit one precomputed proposal, or preserve the complete original state."""
    if skip:
        return original
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("actor proposal fraction must be finite and within [0, 1]")
    if fraction == 1.0:
        return proposal
    params = jax.tree_util.tree_map(
        lambda old, new: old + fraction * (new - old), original.params, proposal.params
    )
    return proposal.replace(params=params)


def commit_pair(originals, proposals, fractions, *, skip):
    """Commit both matched proposals or preserve both original actor states."""
    if len(originals) != 2 or len(proposals) != 2 or len(fractions) != 2:
        raise ValueError("matched actor update requires exactly two proposals")
    if skip:
        return tuple(originals)
    return tuple(
        commit_actor(old, new, fraction, skip=False)
        for old, new, fraction in zip(originals, proposals, fractions)
    )


def _memoize(evaluate):
    cache = {}
    def value(fraction):
        if fraction not in cache:
            cache[fraction] = evaluate(fraction)
        return cache[fraction]
    return value, cache


def _recorded(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def capped_update(original, proposal, evaluate, limit):
    """Commit one KL-capped proposal, recording a skip without changing state."""
    from experiments.exp12.exp3_pilot2_controls import KLMatchError, cap_step

    measured, cache = _memoize(evaluate)
    reason = None
    try:
        fraction, achieved = cap_step(measured, limit)
    except KLMatchError:
        fraction, achieved, reason = 0.0, 0.0, 'match_tolerance'
    except ValueError:
        fraction, achieved, reason = 0.0, 0.0, 'invalid_kl'
    actor = commit_actor(original, proposal, fraction, skip=reason is not None)
    return actor, {'proposed_kl': _recorded(cache.get(1.0)), 'applied_kl': achieved,
                   'scale': fraction, 'skip_reason': reason}


def matched_update(originals, proposals, evaluators):
    """Commit a matched pair together or preserve both actor/optimizer states."""
    from experiments.exp12.exp3_pilot2_controls import match_steps

    if len(evaluators) != 2:
        raise ValueError('matched actor update requires exactly two evaluators')
    measured = [_memoize(evaluate) for evaluate in evaluators]
    scales, applied, reason = match_steps(measured[0][0], measured[1][0])
    proposed = tuple(_recorded(cache.get(1.0)) for _, cache in measured)
    target = min(proposed) if all(value is not None for value in proposed) else None
    actors = commit_pair(originals, proposals, scales, skip=reason is not None)
    return actors, {'proposed_kls': proposed, 'target_kl': target,
                    'applied_kls': applied, 'scales': scales, 'skip_reason': reason}


def kl_evaluator(original, proposal, observations):
    """Evaluate mean old-to-candidate KL on fixed calibration observations."""
    import jax.numpy as jnp

    with jax.default_matmul_precision('highest'):
        old = original.apply(variables={'params': original.params},
                             observations=observations).distribution

    def evaluate(fraction):
        params = proposal.params if fraction == 1.0 else jax.tree_util.tree_map(
            lambda before, after: before + fraction * (after - before),
            original.params, proposal.params,
        )
        with jax.default_matmul_precision('highest'):
            candidate = original.apply(variables={'params': params},
                                       observations=observations).distribution
            return float(jnp.mean(old.kl_divergence(candidate)))

    return evaluate
