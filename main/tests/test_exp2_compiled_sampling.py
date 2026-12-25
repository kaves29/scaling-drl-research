"""The compiled sampler used for V and held-out collection matches the eager expression."""
import unittest
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from experiments.exp1 import compose_config
from scale_rl.agents import create_agent
from scale_rl.agents.sac.sac_agent import _sample_sac_actions


class CompiledSamplingTest(unittest.TestCase):
    def test_same_key_stream_and_actions(self):
        cfg = compose_config(str(Path(__file__).parents[1] / "configs"), "online_exp2_official_reference_small",
                             ["env=dmc_hard", "env_name=dog-run", "seed=1"], allow_pilot=True)
        OmegaConf.set_struct(cfg, False)
        cfg.agent.critic_num_blocks, cfg.agent.critic_hidden_dim = 1, 16
        agent = create_agent(gym.spaces.Box(-np.inf, np.inf, (1, 7), np.float32),
                             gym.spaces.Box(-1, 1, (1, 3), np.float32), cfg.agent)
        actor = getattr(agent, "agent", agent).actor
        eager_key = compiled_key = jax.random.PRNGKey(5)
        for step in range(4):
            obs = jnp.asarray(np.random.default_rng(step).normal(size=(1, 7)).astype(np.float32))
            eager_key, subkey = jax.random.split(eager_key)
            eager = np.asarray(actor(observations=obs, temperature=1.0).sample(seed=subkey))
            compiled_key, compiled = _sample_sac_actions(compiled_key, actor, obs, 1.0)
            np.testing.assert_array_equal(np.asarray(eager_key), np.asarray(compiled_key))
            np.testing.assert_allclose(eager, np.asarray(compiled), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
