"""Application study: every study has exactly its runs, whatever the seed grouping."""

import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from application import config

spec = importlib.util.spec_from_file_location("app_manifest", Path(__file__).parents[1] / "scripts/app/manifest.py")
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)
PLAN = OmegaConf.to_container(OmegaConf.load(config.CONFIG_DIR / "app" / "studies.yaml"))


@pytest.mark.parametrize(
    "study,runs",
    [("exp1", 450), ("oracle", 150), ("pilot2", 120), ("pilot3", 180), ("reward_sweep", 36), ("length_check", 20)],
)
@pytest.mark.parametrize("k", [1, 4])
def test_counts_and_uniqueness(study, runs, k):
    jobs = manifest.study_jobs(PLAN, study, {c: k for c in PLAN["seeds_per_process"]})
    found = [(tuple(j["overrides"][:-1]), s) for j in jobs for s in j["seeds"]]
    assert len(found) == len(set(found)) == runs == PLAN["studies"][study]["runs"]
    assert all(len(j["seeds"]) <= k for j in jobs)
    shards = [j for i in range(7) for j in jobs[i::7]]
    assert len(shards) == len(jobs)


def test_every_condition_composes_to_its_own_run():
    names, projects = set(), set()
    for study in PLAN["studies"]:
        for job in manifest.study_jobs(PLAN, study, {c: 10 for c in PLAN["seeds_per_process"]})[::7]:
            cfg = config.compose(job["config"], job["overrides"])
            assert list(cfg.seeds) == job["seeds"]
            for path in manifest.run_dirs(job):
                assert path not in names
                names.add(path)
            projects.add(cfg.project_name)
    assert projects == {
        "echocritic_app_official_exp1",
        "echocritic_app_pilot1_ledger",
        "echocritic_app_pilot2_aliasing",
        "echocritic_app_pilot3_critic_swap",
        "echocritic_app_dev",
    }


def test_experiment_1_and_the_pilots_share_every_other_setting():
    def settings(name, *overrides):
        cfg = config.as_dict(config.compose(name, overrides))
        return {
            k: v
            for k, v in cfg.items()
            if k not in ("project_name", "seed", "seeds", "history", "swap", "ledger", "agent")
        }

    base = settings("app/exp1")
    assert settings("app/pilot2") == base and settings("app/pilot1") == base
    changed = {k for k, v in settings("app/pilot3").items() if v != base[k]}
    assert changed == {
        "num_env_steps",
        "num_interaction_steps",
        "evaluation_per_interaction_step",
        "checkpoint",
        "buffer",
        "env",
    }
