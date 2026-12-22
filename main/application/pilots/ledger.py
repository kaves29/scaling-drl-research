"""Pilot 1, knowledge ledger: what does each Experiment 1 network know, and what is it worth?

For every environment, critic size and seed, the networks of the four information types are read out on the
SAME replay states (an equal share from each type's replay), so differences come from the networks and not
from where each policy drove. The return side (gap to the oracle, loss when the RSSI history is scrambled)
was measured during training and is copied from the runs' logs.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import wandb
from application import config, layouts
from application.agent import Learner, stack
from application.diagnostics import PROBE, Diagnostics
from application.features import Features, make_maps
from application.logging import run_dir
from application.pilots.swap import completed, source_config
from application.train import load_tree, prepare_jax
from utils.atomic_io import atomic_write_text
from utils.paths import wandb_dir


def common_states(paths, n, seed):
    """n replay rows, an equal share from every run."""
    rng, parts = np.random.default_rng([PROBE, seed]), []
    for path in paths:
        with np.load(path / "snapshots" / "replay.npz", allow_pickle=False) as data:
            pick = np.sort(rng.integers(0, len(data["state"]), n // len(paths)))
            parts.append((data["state"][pick], data["action"][pick]))
    return tuple(jnp.asarray(np.concatenate(x)) for x in zip(*parts))


def ledger(cfg, critic, seed, assets):
    """One flat dict of numbers for (environment, critic size, seed)."""
    sources = {info: source_config(cfg, critic, info, cfg.ledger) for info in config.INFO_TYPES}
    paths = {info: run_dir(source, seed) for info, source in sources.items()}
    metas = {info: completed(path) for info, path in paths.items()}
    if any(m["launches"][0]["asset_sha256"] != assets["sha256"] for m in metas.values()):
        raise ValueError(f"{critic} seed {seed}: the runs used other layouts or radio maps")
    state, action = common_states(paths.values(), int(cfg.checks.probe_pool), seed)
    features, maps = Features(cfg, assets["config"]["cell"]), make_maps(assets, float(cfg.task.outage_dbm))
    out, final = {}, {}
    for info, source in sources.items():
        learner = Learner(source, features, maps, None)
        read_out = learner.over_seeds(Diagnostics(source, features, learner).read_out, (0, None, None))
        template = learner._init_seed(int(seed), 1).replace(replay={})
        steps = metas[info]["resolved_config"]["num_env_steps"]
        for fraction in source.checkpoint.snapshots:
            s = load_tree(paths[info] / "snapshots" / f"step_{round(fraction * steps):09d}.npz", template)
            r2 = jax.device_get(read_out(stack([s]), state, action))
            out.update({f"{info}/at_{fraction:g}/probe_r2/{k}": float(v[0]) for k, v in r2.items()})
        last = json.loads((paths[info] / "metrics.jsonl").read_text().splitlines()[-1])
        final[info] = last["eval/avg_return"]
        out[f"{info}/return"] = final[info]
        out[f"{info}/success"] = last["eval/avg_success"]
        if info != "oracle":  # the oracle's actor has no RSSI history
            out[f"{info}/scramble_drop"] = final[info] - last["eval_scrambled/avg_return"]
    for info in ("privileged", "privileged_history", "oracle"):
        out[f"{info}/return_minus_symmetric"] = final[info] - final["symmetric"]
    return out


def run(args):
    cfg = config.compose(args["config_name"], args["overrides"], args["config_path"])
    if "ledger" not in cfg:
        raise ValueError("app_ledger needs the Pilot 1 config (app/pilot1)")
    prepare_jax()
    assets = layouts.load_assets(config.assets_dir(cfg))
    for critic in cfg.ledger.critics:
        for seed in cfg.seeds:
            name = f"{cfg.env_name}_{critic}_seed{seed}"
            values = ledger(cfg, critic, int(seed), assets)
            out = config.results_dir(cfg) / cfg.project_name / f"{name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            identity = {"environment": cfg.env_name, "architecture": critic, "seed": int(seed)}
            atomic_write_text(out, json.dumps({**identity, "values": values}, indent=1))
            tracked = wandb.init(
                project=cfg.project_name,
                dir=wandb_dir(),
                name=name,
                reinit="create_new",
                group=cfg.env_name,
                job_type=critic,
                config={**config.as_dict(cfg), **identity},
            )
            tracked.log(values)
            tracked.finish()
            print(f"[ledger] {name}: {len(values)} values in {out}", flush=True)
