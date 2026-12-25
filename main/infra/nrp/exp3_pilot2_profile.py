"""CPU-only short engineering profile, two checkpoints and no production inputs."""

import collections
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time

import jax
from pathlib import Path
from unittest.mock import patch
from tests import test_exp3_pilot2_unified_integration as f
from experiments.exp12 import (
    exp3_pilot2_runner as r,
    exp3_pilot2_unified as u,
    exp3_pilot2_updates as t,
)
from gymnasium.vector import SyncVectorEnv

from experiments.exp12 import exp3_pilot2_journal as j

import numpy as np
from experiments.exp12.exp3_pilot2_unified_contract import PROTOCOL_V1
from experiments.exp12.replay_exp2_pilot import compose_replay_config
from experiments.exp12.replay_exp2_heldout import HeldoutReplayPilot
from experiments.online_exp2 import OnlineExp2


def fixture(root, name):
    reference = object.__new__(HeldoutReplayPilot)
    config = f.cfg()
    real = compose_replay_config(
        dict(environment=name, seed=1, reference_regime="reference_small")
    )
    config.env = real.env
    config.env_name = name
    config.online_exp2.environments = [name]
    config.env.env_name = name
    config.agent.actor_hidden_dim = 8
    config.agent.actor_num_blocks = 1
    config.online_exp2.branch_raw_steps = 5000
    config.online_exp2.measurement_raw_steps = [0, 2500, 5000]
    OnlineExp2.__init__(reference, config, str(root))
    reference.parent = dict(environment=name, seed=1, architecture="D2W512")
    reference.update_budget = 2
    reference.checks = reference.probes = [1, 2]
    reference.heldout_path = root / "heldout.npz"
    encoded = json.dumps(
        dict(parent=reference.parent, protocol="exp2-heldout-v1", raw_steps=5000),
        sort_keys=True,
    )
    if not reference.heldout_path.exists():
        np.savez(
            reference.heldout_path,
            observation=np.ones(
                (4, *reference.trainer.train_env.single_observation_space.shape),
                np.float32,
            ),
            identity_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
            identity_json=encoded,
        )
    reference.heldout_sha = hashlib.sha256(
        reference.heldout_path.read_bytes()
    ).hexdigest()
    trainer = reference.trainer
    trainer.observations, _ = trainer.train_env.reset()
    trainer.eval_env.reset()
    trainer.timestep = None
    for i in range(8):
        trainer.buffer.add(
            dict(
                observation=np.full(trainer.observations.shape, i / 10, np.float32),
                next_observation=np.full(
                    trainer.observations.shape, (i + 1) / 10, np.float32
                ),
                action=np.zeros(trainer.train_env.action_space.shape, np.float32),
                reward=np.ones(1, np.float32),
                terminated=np.zeros(1, bool),
                truncated=np.zeros(1, bool),
            )
        )
    reference.fresh_done = True
    reference.pilot = True
    config.online_exp2.reference_regime = "reference_small"
    return reference


clock = time.perf_counter
totals = collections.Counter()
calls = collections.Counter()
stack = []


def measure(name, fn):
    def timed(*args, **kwargs):
        stack.append(0)
        start = clock()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = clock() - start
            totals[name] += elapsed - stack.pop()
            calls[name] += 1
            if stack:
                stack[-1] += elapsed

    return timed


def kl(original, proposal, obs, cache=None):
    return measure("KL", original_eval(original, proposal, obs, cache))


original_eval = t.kl_evaluator


def _fixture_child(snapshot, binding, output, groups, stop, parent_pid, options):
    from experiments.exp12.exp3_pilot2_parallel import _child

    horizon = options["horizon"]
    with (
        patch("experiments.exp12.exp3_pilot2_unified_contract.CHECKPOINT_COUNT", 2),
        patch.object(r, "FROZEN_GRADIENT_INTERVAL", 6),
        patch.object(r, "RETURN_MARKERS", (horizon // 2, horizon)),
    ):
        _child(snapshot, binding, output, groups, stop, parent_pid, options)


def run(horizon, name, warmup=1):
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as ctx:
        root = Path(tmp)
        for target, value in [
            ("experiments.exp12.exp3_pilot2_runner.FROZEN_GRADIENT_INTERVAL", 6),
            (
                "experiments.exp12.exp3_pilot2_runner.RETURN_MARKERS",
                (horizon // 2, horizon),
            ),
            ("experiments.exp12.exp3_pilot2_unified.CHECKPOINT_COUNT", 2),
            ("experiments.exp12.exp3_pilot2_unified_contract.CHECKPOINT_COUNT", 2),
        ]:
            ctx.enter_context(patch(target, value))
        ctx.enter_context(patch.object(t, "kl_evaluator", kl))
        for obj, key, phase in [
            (u, "shadow_step", "critic"),
            (u, "save_progress", "parent_save"),
            (u, "training_fingerprint", "hash"),
            (u, "evaluate_checkpoint", "assay"),
            (r, "update_group", "update"),
            (t, "kl_evaluator", "KL"),
            (t, "update_temperature", "temperature"),
            (r.Branch, "collect", "collection"),
            (SyncVectorEnv, "step", "env"),
            (r, "gradient_diagnostics", "evaluation"),
            (j.BranchJournal, "save", "journal"),
            (j.BranchJournal, "restore", "restore"),
            (j, "_digest", "hash"),
            (r.Branch, "snapshot", "snapshot"),
        ]:
            ctx.enter_context(patch.object(obj, key, measure(phase, getattr(obj, key))))

        def short(*args, **kwargs):
            return f.run_parent(*args, **kwargs, horizon=horizon, save_every=10)

        if int(os.environ.get("PILOT2_PROCESSES", 1)) > 1:
            from experiments.exp12 import exp3_pilot2_parallel as parallel

            original = parallel.run_parallel

            def short_parallel(*args, **kwargs):
                return original(*args, **kwargs, horizon=horizon, save_every=10)

            ctx.enter_context(patch.object(parallel, "_child", _fixture_child))
            ctx.enter_context(patch.object(parallel, "run_parallel", short_parallel))
        else:
            ctx.enter_context(patch.object(r, "run_parent", short))
        ref = fixture(root / "reference", name)
        ref.cfg.buffer.min_length = warmup
        if warmup > 1:
            sac = type(ref.trainer._sac_agent)
            ctx.enter_context(
                patch.object(
                    sac, "sample_actions", measure("policy", sac.sample_actions)
                )
            )
        try:
            start = clock()
            success = u.run_longitudinal(
                ref,
                root,
                source_commit=ref.source_commit,
                stop=lambda: False,
                wandb_entity=None,
                # Both short positions are assays; per-assay work is protocol-independent.
                protocol=PROTOCOL_V1,
            )
            elapsed = clock() - start
            if not success:
                raise RuntimeError("incomplete CPU profile")
            phases, counts = totals.copy(), calls.copy()
            verify_start = clock()
            data = f.rows(root)
            verify_seconds = clock() - verify_start
            if len(data) != 20:
                raise ValueError("incomplete branch population")
            encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
            print(
                json.dumps(
                    dict(
                        env=name,
                        warmup=warmup,
                        heldout=ref.heldout_sha,
                        seconds=elapsed,
                        phases=phases,
                        verify_seconds=verify_seconds,
                        counts=counts,
                        rows=len(data),
                        digest=hashlib.sha256(encoded).hexdigest(),
                        shadow=hashlib.sha256(
                            b"".join(
                                json.dumps(
                                    {
                                        k: v
                                        for k, v in json.loads(line).items()
                                        if k != "source_sha256"
                                    },
                                    sort_keys=True,
                                ).encode()
                                for line in (ref.root / "shadow_updates.jsonl")
                                .read_text()
                                .splitlines()
                            )
                        ).hexdigest(),
                        state=u.training_fingerprint(ref)[1],
                    )
                ),
                flush=True,
            )
        finally:
            ref.trainer.close()
            f.wandb.finish()


if __name__ == "__main__":
    if jax.default_backend() != "cpu" or not sys.argv[1:]:
        sys.exit("Set JAX_PLATFORMS=cpu and supply one or more environment names")
    extended = sys.argv[1] == "--warmup"
    sustained = sys.argv[1] == "--sustained"
    for name in sys.argv[2 if extended or sustained else 1 :]:
        totals.clear()
        calls.clear()
        run(256 if sustained else 32 if extended else 8, name, 14 if extended else 1)
