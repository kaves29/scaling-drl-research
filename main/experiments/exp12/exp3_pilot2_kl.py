"""Reuse the SAC actor's traced KL equations without fusing through roundoff boundaries."""
from functools import lru_cache

import numpy as np
import jax
import jax.numpy as jnp


def _bind(equation):
    primitive = equation.primitive
    functions, options = primitive.get_bind_params(equation.params)

    @jax.jit
    def execute(*args):
        result = primitive.bind(*functions, *args, **options)
        return result if primitive.multiple_results else (result,)

    return execute


def _schedule(closed):
    """Pre-index the pure JAX 0.4.34 expression. Never capture current weights."""
    graph = closed.jaxpr
    if graph.effects:
        raise ValueError("unexpected effect in Pilot 2 KL")
    slots = {var: i for i, var in enumerate([*graph.constvars, *graph.invars])}
    steps = []
    size = len(slots)
    for equation in graph.eqns:
        inputs = [(None, v.val) if isinstance(v, jax.core.Literal) else (slots[v], None)
                  for v in equation.invars]
        steps.append((_bind(equation), inputs))
        for var in equation.outvars:
            slots[var] = size
            size += 1
    outputs = [slots[var] for var in graph.outvars]

    def run(*args):
        values = [*closed.consts, *jax.tree.leaves(args)]
        for execute, inputs in steps:
            values.extend(execute(*[values[i] if i is not None else literal for i, literal in inputs]))
        return [values[i] for i in outputs]

    return run


@lru_cache(maxsize=16)
def _program(model, tree, shapes):
    params, obs = tree.unflatten([jax.ShapeDtypeStruct(*s) for s in shapes])

    def distribution(weights, batch):
        return model.apply({"params": weights}, observations=batch).distribution

    import tensorflow_probability.substrates.jax as tfp

    def diagonal(d):
        return tfp.__version__ == "0.24.0" and type(d) is tfp.distributions.MultivariateNormalDiag

    def stats(d):
        scale = jnp.abs(d.scale.diag)
        return [d.loc, scale, jnp.sum(jnp.log(scale), axis=-1)]

    def forward(weights, batch):
        d = distribution(weights, batch)
        return stats(d) if diagonal(d) else jax.tree.leaves(d)

    def distance(weights, batch, old_leaves):
        candidate = distribution(weights, batch)
        if diagonal(candidate):
            # Reproduce TFP 0.24 mvn_linear_operator._kl_brute_force.
            # Its solve multiplies by a reciprocal. Direct division differs.
            loc, scale, logdet = old_leaves
            current = stats(candidate)
            mean, std, logdet_new = current
            ratio = (scale / std)[..., None]
            shifted = (mean - loc)[..., None] * (1.0 / candidate.scale.diag)[..., None]
            trace = jnp.sum(jnp.square(ratio), axis=(-2, -1))
            shift = jnp.sum(jnp.square(shifted), axis=(-2, -1))
            kl = (logdet_new - logdet) + 0.5 * (-loc.shape[-1] + trace + shift)
            return jnp.mean(kl), current
        old = jax.tree.unflatten(jax.tree.structure(candidate), old_leaves)
        return jnp.mean(old.kl_divergence(candidate)), jax.tree.leaves(candidate)

    old = jax.make_jaxpr(forward)(params, obs)
    test = jax.make_jaxpr(distance)(params, obs, jax.eval_shape(forward, params, obs))
    return _schedule(old), _schedule(test)


# Separate dispatches preserve subtraction, multiplication and addition rounding.
_delta = jax.jit(lambda a, b: jax.tree.map(jnp.subtract, b, a))
_scale = jax.jit(lambda f, d: jax.tree.map(lambda v: f * v, d))
_add = jax.jit(lambda a, d: jax.tree.map(jnp.add, a, d))


def _verify_negative(value, old, candidate):
    """Re-evaluate cancellation-sized errors, never clip or relax the KL gate."""
    if len(old) != 3 or not -np.finfo(np.float32).eps * old[0].shape[-1] <= value < 0:
        return value
    mu, sigma, new_mu, new_sigma = (
        np.asarray(x, dtype=np.float64) for x in (*old[:2], *candidate[:2])
    )
    if not (np.all(sigma > 0) and np.all(new_sigma > 0)):
        return value
    # KL per dimension = (exp(t) - 1 - t + standardized shift²)/2.
    with np.errstate(all="ignore"):
        t = 2 * (np.log(sigma) - np.log(new_sigma))
        shift = (new_mu - mu) / new_sigma
        return float(0.5 * np.mean(np.sum(np.expm1(t) - t + shift**2, axis=-1)))


def staged_kl(original, proposal, observations, reuse=None):
    leaves, tree = jax.tree.flatten((original.params, observations))
    with jax.default_matmul_precision("highest"):
        forward, distance = _program(original.network_def, tree, tuple((v.shape, v.dtype) for v in leaves))
        # Only a full accepted proposal becomes the next actor by identity.
        if reuse is not None and reuse.get("actor") is original and reuse["obs"] is observations:
            old = reuse["distribution"]
        else:
            old = forward(original.params, observations)
        if reuse is not None:
            reuse.clear()

    delta = None

    def evaluate(fraction):
        nonlocal delta
        params = proposal.params
        if fraction != 1.0:
            if delta is None:
                delta = _delta(original.params, proposal.params)
            params = _add(original.params, _scale(fraction, delta))
        with jax.default_matmul_precision("highest"):
            value, *candidate = distance(params, observations, old)
            if reuse is not None and fraction == 1.0:
                reuse.update(actor=proposal, obs=observations, distribution=candidate)
            scalar = float(value)
            return _verify_negative(scalar, old, candidate) if scalar < 0 else scalar

    return evaluate


@lru_cache(maxsize=16)
def _temperature_program(tree, specs, target):
    from scale_rl.agents.sac.sac_update import update_temperature

    model, entropy = tree.unflatten([jax.ShapeDtypeStruct(*s) for s in specs])

    def step(model, entropy):
        return update_temperature(model, entropy, target)

    graph, shape = jax.make_jaxpr(step, return_shape=True)(model, entropy)
    return _schedule(graph), jax.tree.structure(shape)


def staged_temperature(model, entropy, target):
    # A fused Adam update changes low bits. Keep the same operation boundaries
    # and retain the source counter type across both fresh and restored runs.
    inputs = model.replace(update_step=jnp.asarray(model.update_step)), entropy
    leaves, tree = jax.tree.flatten(inputs)
    call, output = _temperature_program(tree, tuple((v.shape, v.dtype) for v in leaves), target)
    result, info = output.unflatten(call(*inputs))
    return result.replace(update_step=model.update_step + 1), info
