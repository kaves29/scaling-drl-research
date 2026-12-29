"""Exp3 online runs: the official Exp1 training, keeping snapshots for the exam.

Probes, forking and critic measurements are off (none of them feeds back into training).
The run saves its complete state every SAVE_EVERY interactions, and on SIGTERM, and
resumes from it. Exit code 75 means "stopped early, start me again".

    python -m experiments.exp12.exp3_online_train --env dog-run --critic D4W1536 \
        --seed 1 --run-dir /abs/path
"""

import argparse
import json
from pathlib import Path
import random
import shutil
import signal
import sys

import numpy as np

from experiments.exp1 import compose_config, record_metadata
from experiments.exp12.official_exp1 import ENVIRONMENTS
from experiments.exp12.precision import (
    configure_compilation_cache,
    set_matmul_precision,
)
from experiments.exp12.state import latest_state_dir
from experiments.exp12.trainer import Exp12Trainer
from utils.atomic_io import atomic_write_text

EXPERIMENT = "exp3_online"
CRITICS = {"D2W512": (2, 512), "D4W1536": (4, 1536)}
SNAPSHOT_FRACTIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
SAVE_EVERY = 100_000  # interactions, as in Exp1
EXIT_RESUME = 75


def config(environment, critic, seed, overrides=()):
    blocks, width = CRITICS[critic]
    return compose_config(
        str(Path(__file__).parents[2] / "configs"),
        "base_exp1_official",
        [
            "env=" + dict(ENVIRONMENTS)[environment],
            "env_name=" + environment,
            f"seed={seed}",
            f"critic_num_blocks={blocks}",
            f"critic_hidden_dim={width}",
            "project_name=echocritic_exp3_online",
            "run_role=dev",  # a pilot: official analysis drops it
            "critic_measurements.enabled=false",
            "probe.enabled=false",
            "fork.enabled=false",
            *overrides,
        ],
    )


def snapshot_steps(total):
    return sorted({max(1, int(round(f * total))) for f in SNAPSHOT_FRACTIONS})


def save_snapshot(trainer, run_dir):
    """Agent and normalizer only (no replay); renamed into place when complete."""
    path = run_dir / "snapshots" / f"step_{trainer.interaction_step:09d}"
    partial = path.with_name(path.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    trainer.agent.save_checkpoint(str(partial))
    last = max((r["interaction_step"] for r in trainer.eval_rows), default=None)
    info = {
        "interaction_step": trainer.interaction_step,
        "eval_step": last,
        "eval_returns": (
            [r["return"] for r in trainer.eval_rows if r["interaction_step"] == last]
            # An older evaluation would not describe these weights.
            if last == trainer.interaction_step
            else []
        ),
    }
    (partial / "snapshot.json").write_text(json.dumps(info))
    shutil.rmtree(path, ignore_errors=True)
    partial.rename(path)


class Stop(Exception):
    pass


def train(cfg, run_dir, save_every=SAVE_EVERY):
    """Returns 0 when the run is complete, EXIT_RESUME after SIGTERM."""
    run_dir = Path(run_dir).resolve()
    if (run_dir / "DONE").exists():
        return 0
    asked = []
    previous = signal.signal(signal.SIGTERM, lambda *_: asked.append(True))
    try:
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        state_root = run_dir / "state"
        latest = latest_state_dir(state_root)
        run_dir.mkdir(parents=True, exist_ok=True)
        record_metadata(cfg, run_dir, latest is not None, EXPERIMENT)
        trainer = Exp12Trainer(cfg, str(run_dir))
        if latest is None:
            trainer.start()
        else:
            trainer.restore(latest)
            print(f"[exp3] resumed at step {trainer.interaction_step}", flush=True)
        total = int(cfg.num_interaction_steps)
        snapshots = set(snapshot_steps(total))

        def after_step(t):
            if t.interaction_step in snapshots:
                save_snapshot(t, run_dir)
            stop = bool(asked) and t.interaction_step < total
            if stop or (
                t.interaction_step % save_every == 0 and t.interaction_step < total
            ):
                t.save(state_root)
            if stop:
                raise Stop

        try:
            trainer.train(total, after_step=after_step)
        except Stop:
            print(f"[exp3] stopped at step {trainer.interaction_step}", flush=True)
            return EXIT_RESUME
        finally:
            trainer.close()
        trainer.save(state_root)
        atomic_write_text(run_dir / "DONE", json.dumps({"interaction_step": total}))
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", required=True, choices=dict(ENVIRONMENTS))
    parser.add_argument("--critic", required=True, choices=CRITICS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--overrides", nargs="*", default=(), help="tests only")
    args = parser.parse_args()
    set_matmul_precision()
    configure_compilation_cache()
    cfg = config(args.env, args.critic, args.seed, args.overrides)
    return train(cfg, args.run_dir)


if __name__ == "__main__":
    sys.exit(main())
