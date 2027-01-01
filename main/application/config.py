"""Config composition shared by every application entry point."""

import os
from pathlib import Path

import hydra
import omegaconf
from hydra.core.global_hydra import GlobalHydra

from utils.paths import config_root, results_path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
OFFICIAL_SEEDS = range(1, 11)
# The "_obs" critics read the sensors as well as the true state. Runs named without it (before 29 December 2026)
# read the true state only; the new names keep the two apart.
INFO_TYPES = ("symmetric", "privileged_obs", "privileged_history_obs", "oracle_obs")
TRIAL_INFO_TYPES = ("privileged_obs_nomaps",)  # opt-in; the official analysis and Pilot 1 leave them out


def compose(config_name="app/base", overrides=(), config_path=None):
    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(version_base=None, config_dir=os.path.abspath(config_path or CONFIG_DIR)):
        cfg = hydra.compose(config_name=config_name, overrides=list(overrides))
    omegaconf.OmegaConf.register_new_resolver("eval", eval, replace=True)
    omegaconf.OmegaConf.resolve(cfg)
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg.info not in (*INFO_TYPES, *TRIAL_INFO_TYPES):
        raise ValueError(f"info must be one of {(*INFO_TYPES, *TRIAL_INFO_TYPES)}, got {cfg.info}")
    if cfg.run_role not in ("official", "dev"):
        raise ValueError(f"run_role must be official or dev, got {cfg.run_role}")
    seeds = list(cfg.seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    official = [s in OFFICIAL_SEEDS for s in seeds]
    if cfg.run_role == "official" and not all(official) or cfg.run_role == "dev" and any(official):
        raise ValueError(
            f"seeds {seeds} do not fit run_role={cfg.run_role}: official runs use seeds 1-10, "
            "development runs use 101 and above"
        )


def as_dict(node):
    return omegaconf.OmegaConf.to_container(node, resolve=True)


def assets_dir(cfg):
    root = config_root(cfg.assets_root, "assets_root", results_path("app_assets"))
    return Path(root) / cfg.env.env_name


def results_dir(cfg):
    return Path(config_root(cfg.results_root, "results_root", results_path("app")))
