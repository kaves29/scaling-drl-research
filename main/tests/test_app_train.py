"""Application study: the whole training loop on CPU with tiny networks, W&B offline, resume, snapshots.

Needs the application environment and APP_TEST_ASSETS (see test_app_env.py).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("isaaclab")
ASSETS = os.environ.get("APP_TEST_ASSETS")
if not ASSETS:
    pytest.skip("APP_TEST_ASSETS is not set", allow_module_level=True)

os.environ["WANDB_MODE"] = "offline"
os.environ["EXP12_JAX_CACHE_DIR"] = "off"

import wandb  # noqa: E402

from application import config, train  # noqa: E402

TINY = [
    "layouts.train=4",
    "layouts.heldout=2",
    "critic_hidden_dim=16",
    "critic_num_blocks=1",
    "actor_hidden_dim=8",
    "env.num_train_envs=4",
    "evaluation_rovers=6",
    "num_env_steps=800",
    "logging_per_interaction_step=80",
    "evaluation_per_interaction_step=160",
    "num_eval_episodes=6",
    "checks.train_layout_episodes=4",
    "checks.heldout_steps=30",
    "checks.td_batch=32",
    "checks.probe_pool=64",
    "checkpoint.every=320",
    "buffer.min_length=40",
    "buffer.sample_batch_size=8",
    "diagnostics.kl_reference_size=8",
    "task.max_steps=30",
    "probe.rounds=2",
    "probe.steps=5",
    "probe.pool_size=64",
    "probe.batch_size=8",
    "probe.eval_chunk=32",
    "trigger.resamples=50",
]


def arguments(root, *extra):
    return {
        "config_name": "app/base",
        "config_path": str(config.CONFIG_DIR),
        "overrides": [f"assets_root={ASSETS}", f"results_root={root}", "seeds=[101,102]", *TINY, *extra],
    }


def rows(cfg, seed):
    return [json.loads(x) for x in (train.run_dir(cfg, seed) / "metrics.jsonl").read_text().splitlines()]


def test_train_crash_resume_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    args = arguments(tmp_path, "info=privileged_history_obs", "history=4")
    cfg = config.compose(args["config_name"], args["overrides"], args["config_path"])
    advance, seen = train.AppTrainer.advance, {}

    def crash(self):
        if self.count == 480:
            seen["before"] = [
                float(x)
                for x in np.asarray(self.s.critic.params["VmapSACCritic_0"]["encoder"]["Dense_0"]["kernel"]).sum(
                    (1, 2, 3)
                )
            ]
            raise KeyboardInterrupt
        advance(self)

    monkeypatch.setattr(train.AppTrainer, "advance", crash)
    with pytest.raises(KeyboardInterrupt):
        train.run(args)
    wandb.teardown()  # a real crash ends the process
    first = rows(cfg, 101)
    assert [x["transitions"] for x in first] == [0, 80, 160, 240, 320, 400, 480]
    assert not (train.run_dir(cfg, 101) / "DONE").exists()
    with open(train.run_dir(cfg, 101) / "metrics.jsonl", "a") as f:
        f.write('{"transitions": 5')  # a row cut off by a killed pod

    def watch(self):
        seen.setdefault("resumed_at", self.count)
        advance(self)

    monkeypatch.setattr(train.AppTrainer, "advance", watch)
    train.run(args)
    assert seen["resumed_at"] == 320
    for seed in (101, 102):
        run = train.run_dir(cfg, seed)
        log = rows(cfg, seed)
        assert [x["transitions"] for x in log] == list(range(0, 801, 80))
        assert (run / "DONE").exists()
        meta = json.loads((run / "run_metadata.json").read_text())
        assert len(meta["launches"]) == 2 and meta["identity"]["info"] == "privileged_history_obs"
        check = [x for x in log if "probe/check_index" in x]
        assert [x["probe/check_index"] for x in check] == [1, 2, 3, 4, 5]
        last = log[-1]
        for key in (
            "train/critic_loss",
            "train/actor_grad_cosine",
            "train/policy_kl",
            "train/critic_q1_srank",
            "train/actor_gnorm_std",
            "eval/avg_return",
            "eval/connected_success_1s",
            "eval/reward/outage",
            "eval_train/avg_return",
            "eval_scrambled/avg_return",
            "generalisation/return_gap",
            "supplementary/gap1",
            "supplementary/mc/mse",
            "heldout/test_td_mse",
            "probe/loss_iqm",
            "probe_r2/critic/LayerNorm_0/radio_at_pose",
            "teaching/q_change/radio",
            "data/share_outage",
        ):
            assert np.isfinite(last[key]), key
        assert last["train/updates"] == 2 * (800 - 40 + 4)
        with np.load(run / "snapshots" / "replay.npz") as replay:
            assert replay["state"].shape[0] == 800
        with np.load(run / "eval" / "eval_000000800.npz") as e:
            assert sorted(e["episode"]) == list(range(6)) and e["rows"].shape[0] == e["length"].sum()
    assert not list((train.run_dir(cfg, 101).parent / "_groups").glob("*"))
    # The window right after the resume point repeats the crashed run: same data streams, same weights.
    again = rows(cfg, 101)[5]
    for key in ("train/critic_loss", "train/actor_loss", "train/entropy", "rollout/avg_return"):
        if key in first[5]:
            assert np.isclose(again[key], first[5][key], rtol=0.02, atol=0.02), key
    train.run(args)  # complete: returns without training
    assert len(rows(cfg, 101)) == 11

    # One seed in its own process: the validation set V comes from the files of seed 102.
    alone = arguments(tmp_path, "info=privileged_history_obs", "history=4", "seeds=[103]")
    train.run(alone)
    last = rows(cfg, 103)[-1]
    assert last["supplementary/validation_seed"] == 102 and np.isfinite(last["supplementary/gap1"])


def test_official_seed_rules():
    with pytest.raises(ValueError):
        config.compose(overrides=["run_role=official", "seeds=[101]"])
    with pytest.raises(ValueError):
        config.compose(overrides=["seeds=[1]"])
