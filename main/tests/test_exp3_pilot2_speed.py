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
    for size in (1e-5, 1e-3, 1.0):
        proposal = SimpleNamespace(
            params=jax.tree.map(lambda u, v: u + size * (v - u), a, b)
        )
        before = kl_evaluator(old, proposal, observations)
        after = staged_kl(old, proposal, observations)
        for fraction in (0.0, 1.0, 0.5, 0.25, 1 / 4096, 4095 / 4096):
            assert (
                np.float64(before(fraction)).tobytes()
                == np.float64(after(fraction)).tobytes()
            )


def test_temperature_state_and_metrics():
    import optax
    from scale_rl.agents.sac.sac_network import SACTemperature
    from scale_rl.agents.sac.sac_update import update_temperature
    from scale_rl.networks.trainer import Trainer
    from experiments.exp12.exp3_pilot2_kl import staged_temperature

    a = b = Trainer.create(
        network_def=SACTemperature(0.01),
        network_inputs={"rngs": jax.random.PRNGKey(42)},
        tx=optax.adamw(1e-4, weight_decay=0.0),
        sparse=False,
        network_mask=None,
    )
    for i in range(500):
        entropy = jnp.float32(np.sin(i) * 30)
        a, left = update_temperature(a, entropy, -10.5)
        b, right = staged_temperature(b, entropy, -10.5)
        assert jax.tree.structure((a, left)) == jax.tree.structure((b, right))
        for x, y in zip(jax.tree.leaves((a, left)), jax.tree.leaves((b, right))):
            assert np.asarray(x).dtype == np.asarray(y).dtype
            assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_first_in_tolerance_is_not_the_final_kl():
    from experiments.exp12.exp3_pilot2_controls import cap_step

    def evaluate(fraction):
        return 0.0117 * fraction ** 2

    early = cap_step(evaluate, 0.003, refinements=1)
    final = cap_step(evaluate, 0.003)
    assert early == (0.5, 0.002925)
    assert final[0] == 2074 / 4096
    assert early[1] < final[1] <= 0.003


def test_spot_diagnostics_observe_without_retry():
    from experiments.exp12 import exp3_pilot2_controls as controls
    from infra.nrp.exp3_pilot2_spot import diagnostics

    original = controls._kl
    calls = []
    with diagnostics() as stats:
        with pytest.raises(ValueError, match="invalid policy KL"):
            controls.cap_step(lambda x: calls.append(x) or (0.1 if x else -1e-9), 0.01)
    assert controls._kl is original
    assert calls == [1.0, 0.0]
    assert stats["invalid_by_fraction"] == {"0.0": 1}


def test_kl_version_fallback(monkeypatch):
    import tensorflow_probability.substrates.jax as tfp
    from experiments.exp12.exp3_pilot2_kl import _program

    monkeypatch.setattr(tfp, "__version__", "unqualified")
    _program.cache_clear()
    try:
        test_real_shape_kl(83, 39)
    finally:
        _program.cache_clear()


def test_humanoid_negative_refinement_recomputed_without_clamping():
    network = SACActor("residual", 1, 8, 21, jnp.float32)
    x = jax.random.normal(jax.random.PRNGKey(4), (256, 67))
    params = network.init(jax.random.PRNGKey(1), x)["params"]
    old = SimpleNamespace(params=params, network_def=network, apply=network.apply)
    new = SimpleNamespace(params=jax.tree.map(lambda v: v + 34 * 1e-7, params))
    assert kl_evaluator(old, new, x)(1 / 4096) < 0
    assert 0 < staged_kl(old, new, x)(1 / 4096) < 1e-7
