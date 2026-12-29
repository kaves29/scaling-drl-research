"""Load one finished official Exp2 run as a read-only parent for Exp3 Pilot 3."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from orbax.checkpoint import type_handlers

from experiments.exp1 import compose_config
from experiments.exp12.envs import _make_one_env
from experiments.exp12.official_exp1 import ENVIRONMENTS
from experiments.exp12.online_exp2_pilot import _hash, frozen_normalizer
from experiments.exp12.state import latest_state_dir, load_meta
from scale_rl.agents import create_agent
from scale_rl.agents.sac.sac_network import SACCritic
from scale_rl.networks.trainer import Trainer

PROTOCOL = "exp2-official-v1"
ARCHITECTURES = {"small": (2, 512), "large": (4, 1536)}
RAW_STEPS = 1_000_000
FILES = (
    "online_exp2_manifest.json",
    "online_exp2.msgpack",
    "official_exp2.pkl",
    "buffer.npz",
    "obs_rms.pkl",
    "meta.pkl",
    "agent_ckpt",
)


@dataclass(frozen=True)
class Parent:
    identity: dict
    cfg: object
    actor: Trainer
    alpha: float
    critics: dict
    replay_observations: np.ndarray  # raw simulator units
    normalize: Callable
    gamma: float
    reward_scale: float
    saved_eval_returns: list
    provenance: dict
    # Pilot 4: the run's own (active) critic and the rest of the replay.
    reference_critic: object = None
    replay: dict = None  # actions, rewards, terminateds, next_observations (raw)


def compose_official_config(identity):
    """The config the official launcher at 954b51e built for this run."""
    raw = [RAW_STEPS * i // 20 for i in range(1, 21)]
    schedule = {
        "reference_raw_steps": RAW_STEPS,
        "training_interactions": RAW_STEPS // 2,
        "checkpoint_raw_steps": raw,
        "checkpoint_steps": [x // 2 for x in raw],
    }
    return compose_config(
        str(Path(__file__).parents[2] / "configs"),
        "online_exp2_official_" + identity["reference_regime"],
        [
            "env=" + dict(ENVIRONMENTS)[identity["environment"]],
            "env_name=" + identity["environment"],
            "seed=" + str(identity["seed"]),
            *(f"online_exp2.{k}={json.dumps(v)}" for k, v in schedule.items()),
        ],
        allow_pilot=True,
    )


def env_args(cfg):
    """Arguments of the training environment, in raw reward units."""
    names = ("env_type", "env_name", "seed", "rescale_action", "no_termination")
    names += ("action_repeat", "max_episode_steps")
    return {**{name: cfg.env[name] for name in names}, "reward_scale": 1.0}


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _critic(cfg, architecture, params, obs_dim, action_dim):
    blocks, width = architecture
    network = SACCritic(
        block_type=cfg.agent.critic_block_type,
        num_blocks=blocks,
        hidden_dim=width,
        dtype=jnp.float32,
    )
    expected = jax.eval_shape(
        network.init,
        jax.random.PRNGKey(0),
        jnp.zeros((1, obs_dim)),
        jnp.zeros((1, action_dim)),
    )["params"]
    layout = lambda tree: jax.tree.map(lambda x: (x.shape, str(x.dtype)), tree)
    if layout(expected) != layout(params):
        raise ValueError("saved critic does not have the expected architecture")
    return Trainer(
        network_def=network, params=jax.tree.map(jnp.asarray, params), tx=None
    )


def allow_gpu_checkpoints():
    """Orbax 0.5.3 looks the saving GPU up by name and fails on a host without it."""
    type_handlers._deserialize_sharding_from_json_string.device_map = {
        **{f"cuda:{i}": jax.devices()[0] for i in range(8)},
        **{str(device): device for device in jax.local_devices()},
    }


def load_parent(run_dir, expected_commit):
    """Refuse anything but a complete run whose saved identity and hashes agree."""
    run_dir = Path(run_dir).resolve()

    def require(condition, message):
        if not condition:
            raise ValueError(f"{run_dir.name}: {message}")

    require((run_dir / "analysis.json").is_file(), "unfinished run (no analysis.json)")
    state = latest_state_dir(run_dir / "state")
    require(state is not None, "no saved state")
    for name in FILES:
        require((state / name).exists(), f"missing {name}")
    files = {
        str(path.relative_to(state)): file_sha256(path)
        for path in sorted(state.rglob("*"))
        if path.is_file()
    }
    binding = json.loads((run_dir / "official_protocol.json").read_text())
    manifest = json.loads((state / "online_exp2_manifest.json").read_text())
    for found in (binding["protocol"], manifest["protocol"]):
        require(found == PROTOCOL, f"protocol {found!r}, expected {PROTOCOL!r}")
    require(
        manifest["source_commit"] == expected_commit,
        f"saved by commit {manifest['source_commit']}, expected {expected_commit}",
    )
    for name, key in (
        ("online_exp2.msgpack", "payload_sha256"),
        ("official_exp2.pkl", "official_sha256"),
    ):
        require(files[name] == manifest[key], f"{name} hash mismatch")

    identity = binding["identity"]
    cfg = compose_official_config(identity)
    config_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    require(
        hashlib.sha256(config_yaml.encode()).hexdigest() == manifest["config_sha256"],
        "config differs from the one the run was trained with",
    )
    require(not cfg.agent.critic_use_cdq, "twin critics are not supported")

    meta = load_meta(state)
    steps = meta["interaction_step"]
    require(
        meta["raw_env_steps"] == RAW_STEPS,
        f"unfinished run ({meta['raw_env_steps']} of {RAW_STEPS} raw steps)",
    )
    with np.load(state / "buffer.npz", allow_pickle=False) as replay:
        observations = replay["observations"]
        names = ("actions", "rewards", "terminateds", "next_observations")
        rest = {name: replay[name] for name in names}
    require(np.all(np.isfinite(observations)), "nonfinite replay observations")
    require(
        all(
            len(x) == len(observations) and np.all(np.isfinite(x))
            for x in rest.values()
        ),
        "replay arrays differ in length or are nonfinite",
    )

    env = _make_one_env(**env_args(cfg))
    try:
        spaces = env.observation_space, env.action_space
    finally:
        env.close()
    obs_dim, action_dim = (space.shape[0] for space in spaces)
    require(observations.shape[1:] == (obs_dim,), "replay shape differs from simulator")

    payload = flax.serialization.msgpack_restore(
        (state / "online_exp2.msgpack").read_bytes()
    )["shadows"]
    counters = {name: int(shadow["updates"]) for name, shadow in payload.items()}
    require(
        counters == dict.fromkeys(ARCHITECTURES, int(meta["update_step"]))
        and manifest["interaction_step"] == steps == len(observations),
        f"counters disagree: {counters}, {meta['update_step']} updates, "
        f"{steps} interactions, {len(observations)} replay rows",
    )
    critics = {
        name: _critic(
            cfg, architecture, payload[name]["critic"]["params"], obs_dim, action_dim
        )
        for name, architecture in ARCHITECTURES.items()
    }
    del payload

    agent_cfg = cfg.agent.copy()
    agent_cfg.critic_num_blocks, agent_cfg.critic_hidden_dim = ARCHITECTURES[
        identity["reference_regime"].removeprefix("reference_")
    ]
    agent = create_agent(*spaces, agent_cfg)
    allow_gpu_checkpoints()
    agent.load_checkpoint(str(state))
    rms = agent.obs_rms
    # Training updates the statistics once per interaction after the first.
    require(
        rms.mean.shape == rms.var.shape == (1, obs_dim)  # one training env
        and np.all(np.isfinite(rms.mean))
        and np.all(rms.var >= 0)
        and abs(float(rms.count) - (steps - 1)) < 0.5,
        f"normalizer does not belong to this state (count {float(rms.count)})",
    )
    normalize, normalizer_id = frozen_normalizer(agent)
    sac = agent.agent

    # The run's own last diagnostic hashed the same actor and statistics.
    verified = False
    diagnostic = run_dir / "official" / f"raw_{RAW_STEPS:08d}" / "metrics.json"
    if diagnostic.is_file():
        reference = json.loads(diagnostic.read_text())["state"]["reference"]
        require(
            reference["actor"] == _hash(sac.actor)
            and reference["temperature"] == _hash(sac.temperature)
            and reference["normalizer"] == normalizer_id,
            "actor, temperature or normalizer differs from the run's last diagnostic",
        )
        verified = True

    evals = meta["eval_rows"]
    last_eval = max((row["interaction_step"] for row in evals), default=None)
    return Parent(
        identity=identity,
        cfg=cfg,
        actor=sac.actor,
        alpha=float(sac.temperature()),
        critics=critics,
        replay_observations=observations,
        normalize=normalize,
        gamma=float(cfg.gamma),
        reward_scale=float(cfg.env.reward_scale),
        saved_eval_returns=[
            row["return"] for row in evals if row["interaction_step"] == last_eval
        ],
        provenance={
            "exp2_commit": expected_commit,
            "exp2_source_sha256": manifest["source_sha256"],
            "exp2_config_sha256": manifest["config_sha256"],
            "state": state.name,
            "files_sha256": files,
            "actor_matches_last_diagnostic": verified,
        },
        reference_critic=sac.critic,
        replay=rest,
    )
