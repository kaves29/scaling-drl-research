"""Split a critic into its line at the parent's average action and its brakes."""

import jax
import jax.numpy as jnp
import numpy as np


def policy(actor, obs):
    """Mean and standard deviation of the actor before the tanh squash."""
    dist = actor(observations=obs).distribution
    return dist.mean(), dist.stddev()


def squash(mean, std, eps):
    """Action in [-1, 1] and its log probability, from the unsquashed sample."""
    u = mean + std * eps
    normal = -0.5 * eps**2 - jnp.log(std) - 0.5 * np.log(2 * np.pi)
    log_det = 2.0 * (np.log(2.0) - u - jax.nn.softplus(-2.0 * u))
    return jnp.tanh(u), (normal - log_det).sum(-1)


def critic_q(critic):
    return lambda obs, a: critic(observations=obs, actions=a).reshape(-1)


def smoothed_slope(q, obs, mean, std, key, n=64):
    """Average action slope over n sampled actions, so ReLU kinks are counted."""
    eps = jax.random.normal(key, (n, *mean.shape))
    slope = jax.grad(lambda a: q(obs, a).sum())
    # One sample at a time: 64 copies of the batch would not fit beside other workers.
    return jax.lax.map(lambda e: slope(jnp.tanh(mean + std * e)), eps).mean(0)


def mixed_q(q_line, q_brakes, obs, a, mu, g_line, g_brakes):
    step = a - mu
    line = q_line(obs, mu) + (g_line * step).sum(-1)
    brakes = q_brakes(obs, a) - q_brakes(obs, mu) - (g_brakes * step).sum(-1)
    return line + brakes
