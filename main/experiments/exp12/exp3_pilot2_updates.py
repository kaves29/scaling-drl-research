"""One synchronized Pilot 2 optimizer tick for one branch or one matched pair."""
from functools import partial

import jax

from experiments.exp12.exp3_pilot2_actor import capped_update, matched_update
from experiments.exp12.exp3_pilot2_kl import staged_kl as kl_evaluator, staged_temperature as update_temperature
from scale_rl.agents.sac.sac_update import (
    update_actor, update_critic, update_target_network,
)


_propose = jax.jit(update_actor, static_argnames=("critic_use_cdq",))


@partial(jax.jit, static_argnames=("gamma", "n_step", "cdq", "tau"))
def _learn(key, actor, critic, target, temperature, batch, gamma, n_step, cdq, tau):
    critic, info = update_critic(key, actor, critic, target, temperature, batch, gamma, n_step, cdq)
    target, _ = update_target_network(critic, target, tau)
    return critic, target, info


def update_group(sacs, batches, calibration, *, rule, learning, learn_temperature, kl_caches=None):
    """Use one precomputed proposal per branch and its own normalized SAC batch.

    Callers pass the same fixed calibration observations for both paired KLs.
    All candidate state is built before either branch's state is installed.
    """
    count = 2 if rule == "matched" else 1
    if len(sacs) != count or len(batches) != count:
        raise ValueError("unexpected branch count for Pilot 2 update rule")
    if rule not in ("matched", "stock", 0.003, 0.01):
        raise ValueError("unknown Pilot 2 update rule")
    keys = [jax.random.split(sac._rng, 3) for sac in sacs]
    originals = [sac.actor for sac in sacs]
    proposals, entropies, evaluators, actor_metrics = [], [], [], []
    for sac, batch, (_, actor_key, _) in zip(sacs, batches, keys):
        proposal, info = _propose(actor_key, sac.actor, sac.critic, sac.temperature,
                                  batch, sac._cfg.critic_use_cdq)
        proposals.append(proposal)
        entropies.append(info["train/entropy"])
        actor_metrics.append(info)
        cache = kl_caches[len(evaluators)] if kl_caches is not None else None
        evaluators.append(kl_evaluator(sac.actor, proposal, calibration, cache))

    if rule == "matched":
        actors, match = matched_update(originals, proposals, evaluators)
        records = [dict(proposed_kl=match["proposed_kls"][i], target_kl=match["target_kl"],
                        applied_kl=match["applied_kls"][i], scale=match["scales"][i],
                        skip_reason=match["skip_reason"]) for i in range(count)]
    elif rule == "stock":
        value = evaluators[0](1.0)
        actors, records = proposals, [dict(proposed_kl=value, applied_kl=value, scale=1.,
                                           skip_reason=None, target_kl=None)]
    else:
        actor, record = capped_update(originals[0], proposals[0], evaluators[0], rule)
        actors, records = [actor], [dict(record, target_kl=rule)]

    pending = []
    for sac, batch, actor, (_, _, critic_key), entropy, record, info in zip(
            sacs, batches, actors, keys, entropies, records, actor_metrics):
        record["actor_proposal"] = {k.removeprefix("train/"): float(v) for k, v in info.items()}
        cfg = sac._cfg
        temperature = sac.temperature
        if learn_temperature:
            temperature, temp_info = update_temperature(temperature, entropy, cfg.temp_target_entropy)
            record["temperature"] = {k.removeprefix("train/"): float(v) for k, v in temp_info.items()}
        critic, target = sac.critic, sac._target_critic
        if learning:
            critic, target, critic_info = _learn(critic_key, actor, critic, target, temperature, batch,
                                                 cfg.gamma, cfg.n_step, cfg.critic_use_cdq, cfg.target_tau)
            record["critic"] = {k.removeprefix("train/"): float(v) for k, v in critic_info.items()}
        pending.append((actor, critic, target, temperature))
    for sac, models, (rng, _, _) in zip(sacs, pending, keys):
        sac._actor, sac._critic, sac._target_critic, sac._temperature = models
        sac._rng = rng
    return records


@partial(jax.jit, static_argnames=("cdq",))
def _diagnostic_gradient(actor, critic, temperature, observations, key, cdq):
    # A shared policy and sampling key give each critic the same actions while
    # retaining the reparameterization derivative through those actions.
    def loss(params):
        distribution = actor.apply(variables={"params": params}, observations=observations)
        actions = distribution.sample(seed=key)
        q = critic(observations=observations, actions=actions)
        if cdq:
            q = jax.numpy.minimum(*q)
        return (temperature() * distribution.log_prob(actions) - q.reshape(-1)).mean()
    return jax.grad(loss)(actor.params)


def gradient_diagnostics(actor, temperature, saved_critics, observations, key, cdq,
                         *, own_critic=None, own_size=None, checkpoint_cache=None):
    """Compare saved critic gradients at the same actor, observations and actions."""
    import numpy as np
    from jax.flatten_util import ravel_pytree

    def vector(critic):
        gradient = _diagnostic_gradient(actor, critic, temperature, observations, key, cdq)
        result = np.asarray(ravel_pytree(gradient)[0], dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite Pilot 2 gradient diagnostic")
        return result

    def compare(left, right):
        a, b = np.linalg.norm(left), np.linalg.norm(right)
        active = (left != 0) | (right != 0)
        return dict(left_norm=float(a), right_norm=float(b),
                    cosine=float(np.dot(left, right) / (a * b)) if a and b else None,
                    difference_norm=float(np.linalg.norm(left - right)),
                    normalized_difference=float(np.linalg.norm(left - right) / (a + b))
                    if a + b else None, active_coordinates=int(active.sum()),
                    sign_agreement=float(np.mean(np.sign(left[active]) == np.sign(right[active])))
                    if active.any() else None)

    # Only the learning critic varies within this parent checkpoint.
    if checkpoint_cache is None:
        checkpoint_cache = {}
    if cdq not in checkpoint_cache:
        saved = {name: vector(saved_critics[name]) for name in ("small", "large")}
        checkpoint_cache[cdq] = saved, compare(saved["small"], saved["large"])
    saved, comparison = checkpoint_cache[cdq]
    records = {"saved_small_vs_large": comparison.copy()}
    if own_critic is not None:
        records["saved_vs_learning"] = compare(saved[own_size], vector(own_critic))
    return records
