"""One W&B run and one results directory per seed.

<results_root>/<project>/<run name>/
    run_metadata.json   config, code commit, package versions, asset hashes, launches
    metrics.jsonl       every logged row (the same numbers as W&B)
    eval/*.npz          step records and per-episode table of every evaluation
    checks/*.npz        raw arrays of every check (held-out set, value errors, probe rounds, visits)
    snapshots/*.npz     weights, optimiser states and normaliser; replay.npz: the replay
    DONE                written last
"""

import importlib.metadata
import json
import uuid
from datetime import datetime, timezone

import numpy as np
import omegaconf

import wandb
from experiments.exp12.precision import runtime_info
from scale_rl.common.logger import get_architecture_id, get_run_info
from application import config
from utils.atomic_io import atomic_write_text
from utils.paths import wandb_dir
from utils.run_metadata import (
    RUN_METADATA_FILENAME,
    build_run_metadata,
    check_resume_matches,
    load_run_metadata,
    record_launch,
    save_run_metadata,
)

DONE = "DONE"
SIMULATOR = ("isaaclab", "newton", "mujoco-warp", "warp-lang", "torch", "numpy")


def seed_config(cfg, seed):
    """The config of one run: independent of which seeds share its process."""
    out = omegaconf.OmegaConf.create(config.as_dict(cfg))
    out.seed = out.agent.seed = int(seed)
    out.seeds = [int(seed)]
    return out


def run_name(cfg, seed):
    """Core run name + information type + history length (+ development tag, + source critic in Pilot 3)."""
    name = f"{get_run_info(seed_config(cfg, seed))['name']}_{cfg.info}_N{cfg.history}"
    if cfg.exp_name != "app":
        name += f"_{cfg.exp_name}"
    return name if cfg.swap is None else f"{name}_from_{cfg.swap.source_critic}"


def run_dir(cfg, seed):
    return config.results_dir(cfg) / cfg.project_name / run_name(cfg, seed)


class RunLog:
    def __init__(self, cfg, seed, assets, wandb_id=None, resume_step=None):
        self.cfg, self.dir, self.row = seed_config(cfg, seed), run_dir(cfg, seed), {}
        for name in ("eval", "checks", "snapshots"):
            (self.dir / name).mkdir(parents=True, exist_ok=True)
        self._write_metadata(cfg, seed, assets, resume_step is not None)
        self.path = self.dir / "metrics.jsonl"
        kept = []
        if resume_step is not None and self.path.exists():  # rows after the restored step are produced again
            text = self.path.read_text()
            # A pod killed while writing leaves a last line without its newline; that row is after the restored step.
            lines = text[: text.rfind("\n") + 1].splitlines()
            kept = [x for x in lines if json.loads(x)["transitions"] <= resume_step]
        atomic_write_text(self.path, "".join(x + "\n" for x in kept))
        info = get_run_info(self.cfg)
        self.wandb_id = wandb_id or uuid.uuid4().hex[:12]
        self.run = wandb.init(
            project=cfg.project_name,
            dir=wandb_dir(),
            name=self.dir.name,
            id=self.wandb_id,
            resume="allow",
            group=f"{info['group']}_{cfg.info}_N{cfg.history}",
            job_type=cfg.info,
            reinit="create_new",
            config=config.as_dict(self.cfg),
        )

    def _write_metadata(self, cfg, seed, assets, resumed):
        arch = get_architecture_id(self.cfg)
        identity = {
            "run_key": f"{cfg.project_name}/{self.dir.name}",
            "run_role": cfg.run_role,
            "architecture": arch,
            "environment": cfg.env_name,
            "seed": int(seed),
            "info": cfg.info,
            "history": int(cfg.history),
        }
        launch = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "resumed": resumed,
            "runtime": runtime_info(),
            "seeds_in_process": [int(x) for x in cfg.seeds],
            "critic_count": 2,
            "packages": {p: importlib.metadata.version(p) for p in SIMULATOR},
            "asset_sha256": assets["sha256"],
            "tx_power_dbm": assets["tx_power_dbm"],
        }
        metadata, path = (
            build_run_metadata(config.as_dict(self.cfg), identity, launch),
            self.dir / RUN_METADATA_FILENAME,
        )
        commit = config.CONFIG_DIR.parent / "COMMIT"  # written by scripts/app/bundle.sh
        if metadata["code"]["commit"] is None and commit.exists():
            metadata["code"]["commit"] = metadata["launches"][0]["commit"] = commit.read_text().strip()
        stored = load_run_metadata(path) if resumed else None
        if stored is not None:
            check_resume_matches(stored, metadata, where=str(self.dir))
            if stored["launches"][0]["asset_sha256"] != assets["sha256"]:
                raise ValueError(f"{self.dir}: layouts or radio maps changed since this run started")
            metadata = record_launch(stored, metadata)
        save_run_metadata(path, metadata)

    def add(self, metrics):
        self.row.update({k: v if isinstance(v, (int, str)) else float(v) for k, v in metrics.items()})

    def flush(self, step, media=None):
        row = {"transitions": int(step), "env_step": int(step) * int(self.cfg.action_repeat), **self.row}  # env_step: core's unit
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.run.log({**row, **(media or {})}, step=int(step))
        self.row = {}

    def save(self, name, **arrays):
        """Raw arrays, e.g. save('eval/heldout_000050000', rows=...)."""
        np.savez_compressed(self.dir / f"{name}.npz", **arrays)

    def finish(self, step):
        atomic_write_text(
            self.dir / DONE,
            json.dumps({"transitions": int(step), "completed_at": datetime.now(timezone.utc).isoformat()}),
        )
        self.run.finish()
