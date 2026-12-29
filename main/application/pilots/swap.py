"""Pilot 3, critic swap: does a better-informed or larger critic teach an existing actor more?

A branch loads a symmetric Experiment 1 actor (with its optimiser, temperature, normaliser and replay),
fits a fresh critic on that replay while the actor is frozen, then trains both together.
"""

import json

import numpy as np

from application import config
from application.agent import Learner, stack
from application.logging import DONE, run_dir
from application.train import finish, load_replay, load_tree, session
from scale_rl.common.logger import get_architecture_id
from utils.run_metadata import RUN_METADATA_FILENAME

FIT_CHUNK = 1_000


def source_config(cfg, critic, info, source):
    """The Experiment 1 config of the runs a pilot reuses. source: the pilot's section with source_project and
    source_results_root; everything not listed here is the Experiment 1 default."""
    blocks, width = critic.removeprefix("D").split("W")
    out = config.compose(
        "app/base",
        [
            f"app/env@env={cfg.env_name.removeprefix('app_')}",
            f"critic_num_blocks={blocks}",
            f"critic_hidden_dim={width}",
            f"actor_num_blocks={cfg.actor_num_blocks}",
            f"actor_hidden_dim={cfg.actor_hidden_dim}",
            f"history={cfg.history}",
            f"env.num_train_envs={cfg.num_train_envs}",
            f"info={info}",
            f"run_role={cfg.run_role}",
            f"seeds=[{','.join(str(x) for x in cfg.seeds)}]",
            f"project_name={source.source_project}",
            f"buffer.sample_batch_size={cfg.buffer.sample_batch_size}",
            f"diagnostics.kl_reference_size={cfg.diagnostics.kl_reference_size}",
        ],
    )
    out.results_root = source.source_results_root
    if get_architecture_id(out) != critic:
        raise ValueError(f"a critic must be named like D2W512, got {critic}")
    return out


def completed(path):
    """Metadata of a finished source run."""
    if not (path / DONE).exists():
        raise ValueError(f"{path} is not a completed source run")
    return json.loads((path / RUN_METADATA_FILENAME).read_text())


def load_source(trainer):
    """Puts the source actors, their replay and normaliser into the trainer; its critics stay freshly initialised."""
    cfg = trainer.cfg
    source = source_config(cfg, cfg.swap.source_critic, "symmetric", cfg.swap)
    learner = Learner(source, trainer.features, None, None)
    actors, steps, paths = [], set(), []
    for seed in cfg.seeds:
        path = run_dir(source, seed)
        meta = completed(path)
        if meta["launches"][0]["asset_sha256"] != trainer.assets["sha256"]:
            raise ValueError(f"{path} was trained on other layouts or radio maps")
        steps.add(round(cfg.swap.snapshot * meta["resolved_config"]["num_env_steps"]))
        paths.append(path)
    if len(steps) != 1:
        raise ValueError(f"the source runs differ in length: {steps}")
    trainer.base = steps.pop()
    trainer.capacity = trainer.base + trainer.total
    trainer.initialise()
    for seed, path in zip(cfg.seeds, paths):
        template = learner._init_seed(int(seed), 1).replace(replay={})
        one = load_tree(path / "snapshots" / f"step_{trainer.base:09d}.npz", template)
        replay = load_replay(
            path / "snapshots" / "replay.npz", trainer.capacity, trainer.features.state_dim, first=trainer.base
        )
        actors.append(
            {"actor": one.actor, "temperature": one.temperature, "normalizer": one.normalizer, "replay": replay}
        )
    trainer.s = trainer.s.replace(**stack(actors))


def fit(trainer):
    """Critic-only updates on the source replay."""
    total, losses = int(trainer.cfg.swap.fit_updates), []
    if total % min(total, FIT_CHUNK):
        raise ValueError(f"swap.fit_updates must be a multiple of {FIT_CHUNK}")
    chunk = min(total, FIT_CHUNK)
    for first in range(0, total, chunk):
        critic, target, info = trainer.learner.fit_critic(trainer.s, first, trainer.base, chunk)
        trainer.s = trainer.s.replace(critic=critic, target_critic=target)
        losses.append({k: np.asarray(v) for k, v in info.items()})
    curves = {k: np.concatenate([x[k] for x in losses], 1) for k in losses[0]}
    for i, log in enumerate(trainer.logs):
        log.save("checks/fit", **{k.replace("/", "_"): v[i] for k, v in curves.items()})
        edge = max(total // 20, 1)
        log.add(
            {
                f"fit/{part}_{k.removeprefix('train/')}": v[i][where].mean()
                for k, v in curves.items()
                for part, where in (("first", slice(edge)), ("last", slice(-edge, None)))
            }
        )
        log.add({"fit/updates": total})


def run(args):
    cfg = config.compose(args["config_name"], args["overrides"], args["config_path"])
    if cfg.swap is None or cfg.info == "oracle_obs":
        raise ValueError("app_swap needs a Pilot 3 config (app/pilot3) and a symmetric or privileged critic")
    with session(cfg) as opened:
        if opened is None:
            return
        trainer, state_root = opened
        if trainer.s is None:
            load_source(trainer)
            fit(trainer)
            trainer.start()
            trainer.evaluate("heldout", "eval")
            media = trainer.check(0)
            for i, log in enumerate(trainer.logs):
                log.flush(0, media[i])
        trainer.train(state_root)
        finish(trainer, state_root)
