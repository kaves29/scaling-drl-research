"""Speed and memory of one condition with K seeds in one process. Development seeds only; W&B is not used.

    python scripts/app/benchmark.py --seeds 4 --critic D2W512 [--info privileged] [--steps 200] [--synthetic]

Prints one JSON line. gpu_hours_per_run is the predicted cost of one full run (training, evaluations and
plasticity probes; compile time and disk writes are not included). --synthetic makes two throw-away layouts
with a distance-only signal, so no asset files are needed (used by preflight.sh).
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["WANDB_MODE"] = "disabled"

import numpy as np  # noqa: E402

from application import config, layouts  # noqa: E402


def synthetic_assets(cfg):
    out = config.assets_dir(cfg)
    layouts.build(config.as_dict(cfg.env), config.as_dict(cfg.layouts), out)
    a = layouts.load_assets(out, need_radio=False)
    base = np.array([x["base_stations"][: int(cfg.layouts.base_stations)] for x in a["layouts"]], np.float32)
    centres = (np.arange(a["clear"].shape[-1]) + 0.5) * a["config"]["cell"]
    x, y = np.meshgrid(centres, centres)
    d = np.hypot(x - base[..., 0, None, None], y - base[..., 1, None, None])
    np.savez(
        out / "radio.npz",
        rssi_dbm=(-50 - 35 * np.log10(np.maximum(d, 0.5))).astype(np.float32),
        base_stations=base,
        tx_power_dbm=0.0,
        layout_hashes=[x["hash"] for x in a["layouts"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--critic", default="D2W512")
    parser.add_argument("--info", default="privileged_history_obs", choices=config.INFO_TYPES)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--overrides", action="append", default=[])
    args = parser.parse_args()
    blocks, width = args.critic[1:].split("W")
    overrides = [
        f"seeds=[{','.join(str(101 + i) for i in range(args.seeds))}]",
        f"critic_num_blocks={blocks}",
        f"critic_hidden_dim={width}",
        f"info={args.info}",
        *args.overrides,
    ]
    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            overrides += [f"assets_root={tmp}", "layouts.train=2", "layouts.heldout=1"]
        cfg = config.compose(overrides=overrides)
        if args.synthetic:
            synthetic_assets(cfg)
        print(json.dumps(measure(cfg, args)), flush=True)


def measure(cfg, args):
    import jax

    from application.env import simulation
    from application.train import AppTrainer, prepare_jax, scene_size

    prepare_jax()
    device = jax.devices()[0]
    assets = layouts.load_assets(config.assets_dir(cfg))
    rovers = scene_size(cfg)
    with simulation(cfg, assets, rovers, "cuda:0" if device.platform == "gpu" else "cpu") as env:
        t = AppTrainer(cfg, env, assets)
        t.logs = []
        t.initialise()
        t.start()

        def timed(f):
            began = time.perf_counter()
            f()
            jax.block_until_ready(t.s.actor.params)
            return time.perf_counter() - began

        def advance(n):
            for _ in range(n):
                t.advance()

        advance(int(cfg.buffer.min_length) // int(cfg.num_train_envs) + 2)  # fills the replay, then compiles
        t.log_window()
        train = timed(lambda: (advance(args.steps), t.log_window())) / args.steps
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(t.s.actor.params)):
            raise RuntimeError("the actor's weights are not finite")
        queue = np.asarray(t.learner.draw(jax.random.PRNGKey(0), (rovers, 1)))
        t.rollout(queue, 0.0, 0, steps=2)
        drive = timed(lambda: t.rollout(queue, 0.0, 0, steps=args.steps)) / args.steps
        size = t.count
        probe = None
        if cfg.probe.enabled:
            t.diagnostics.plasticity(t.s, t.fresh, 1, size)
            probe = timed(lambda: t.diagnostics.plasticity(t.s, t.fresh, 2, size))
        out = {
            "device": device.device_kind,
            "critic": args.critic,
            "info": args.info,
            "seeds": args.seeds,
            "rovers": rovers,  # in the simulator: training and evaluation rovers of all seeds
            "train_ms_per_step": 1e3 * train,
            "drive_ms_per_step": 1e3 * drive,
            "plasticity_check_s": probe,
        }
        # Upper bound for the evaluations: every episode lasts to the time limit.
        turns = lambda n: -(-int(n) // t.drivers) * int(cfg.task.max_steps)
        checks = int(cfg.probe.checks)
        drives = (
            (1 + int(cfg.num_env_steps) // int(cfg.evaluation_per_interaction_step)) * turns(cfg.num_eval_episodes)
            + checks * (turns(cfg.checks.train_layout_episodes) + int(cfg.checks.heldout_steps))
            + len(cfg.checkpoint.snapshots) * turns(cfg.num_eval_episodes)
        )
        seconds = int(cfg.num_env_steps) / int(cfg.num_train_envs) * train + drives * drive + checks * (probe or 0)
        out.update(process_hours=seconds / 3600, gpu_hours_per_run=seconds / 3600 / args.seeds)
        if device.platform == "gpu":
            import torch

            free, total = torch.cuda.mem_get_info()
            out.update(gpu_memory_used_gb=(total - free) / 1e9, gpu_memory_total_gb=total / 1e9)
    return out


if __name__ == "__main__":
    main()
