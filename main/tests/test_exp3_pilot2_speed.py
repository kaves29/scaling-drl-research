"""Exact control comparisons against the pinned eager equations."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.exp12.exp3_pilot2_actor import kl_evaluator
from experiments.exp12.exp3_pilot2_kl import staged_kl
from scale_rl.agents.sac.sac_network import SACActor


@pytest.mark.parametrize("inputs,actions", [(67, 21), (223, 38), (93, 39), (83, 39)])
def test_real_shape_kl(inputs, actions):
    network = SACActor("residual", 1, 128, actions, jnp.float32)
    observations = jax.random.normal(jax.random.PRNGKey(4), (256, inputs))
    a, b = [network.init(jax.random.PRNGKey(i), observations)["params"] for i in (1, 2)]
    old = SimpleNamespace(params=a, apply=network.apply, network_def=network)
    for size in (1e-5, 1e-3):
        proposal = SimpleNamespace(params=jax.tree.map(lambda u, v: u + size * (v-u), a, b))
        before = kl_evaluator(old, proposal, observations)
        after = staged_kl(old, proposal, observations)
        for fraction in (0., 1., .5, .25, 1/4096, 4095/4096):
            assert np.float64(before(fraction)).tobytes() == np.float64(after(fraction)).tobytes()
