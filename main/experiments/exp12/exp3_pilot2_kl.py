"""Reuse the SAC actor's traced KL equations without fusing through roundoff boundaries."""
from functools import lru_cache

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

    def forward(weights, batch):
        return jax.tree.leaves(distribution(weights, batch))

    def distance(weights, batch, old_leaves):
        candidate = distribution(weights, batch)
        old = jax.tree.unflatten(jax.tree.structure(candidate), old_leaves)
        return jnp.mean(old.kl_divergence(candidate))

    old = jax.make_jaxpr(forward)(params, obs)
    test = jax.make_jaxpr(distance)(params, obs, jax.eval_shape(forward, params, obs))
    return _schedule(old), _schedule(test)


def staged_kl(original, proposal, observations):
    leaves, tree = jax.tree.flatten((original.params, observations))
    with jax.default_matmul_precision("highest"):
        forward, distance = _program(original.network_def, tree, tuple((v.shape, v.dtype) for v in leaves))
        old = forward(original.params, observations)

    def evaluate(fraction):
        params = proposal.params if fraction == 1.0 else jax.tree.map(
            lambda before, after: before + fraction * (after - before),
            original.params, proposal.params)
        with jax.default_matmul_precision("highest"):
            return float(distance(params, observations, old)[0])

    return evaluate
