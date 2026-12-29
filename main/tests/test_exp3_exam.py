"""Exp3 online pilot: exam arithmetic, job list, and one tiny train-resume-exam run."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.exp12 import exp3_exam, exp3_exam_report, exp3_online_jobs
from experiments.exp12.exp3_online_train import EXIT_RESUME, snapshot_steps

MAIN = Path(__file__).resolve().parents[1]


def test_shift_has_the_asked_size_along_the_gradient():
    weights = jnp.array([1.0, -2.0, 0.0, 2.0])
    q = lambda obs, a: a @ weights
    a0 = jnp.zeros((3, 4))
    size = jnp.array([0.0, 0.1, 0.1])
    is_random = jnp.array([False, False, True])
    a = exp3_exam.shifted_actions(q, None, a0, size, is_random, jax.random.PRNGKey(0))
    np.testing.assert_allclose(np.sqrt((np.asarray(a) ** 2).mean(-1)), size, atol=1e-6)
    np.testing.assert_allclose(a[1], 0.1 * 2 * weights / 3, atol=1e-6)
    assert not np.allclose(a[2], a[1])


def test_soft_return_skips_the_first_entropy_term():
    rewards, log_probs = np.ones((5, 1)), np.full((5, 1), 2.0)
    got = exp3_exam.soft_returns(rewards, log_probs, 0.5, 0.25, 2, 3)
    want = 1 + 0.5 * (1 - 0.5) + 0.25 * (1 - 0.5)
    np.testing.assert_allclose(got, np.full((2, 1), want))


def test_loading_check():
    saved = list(np.linspace(90, 110, 20))
    assert exp3_exam.matches_saved_eval(saved, saved) is True
    assert exp3_exam.matches_saved_eval(np.zeros(20), saved) is False
    assert exp3_exam.matches_saved_eval(saved, []) is None


def test_cells_snapshots_and_run_search(tmp_path):
    assert len(exp3_online_jobs.CELLS) == 24
    assert snapshot_steps(500_000) == [50_000 * k for k in (1, 2, 4, 6, 8, 10)]
    project = "echocritic_official_exp1"
    for folder, role, experiment in (
        ("a/b", "confirmatory", "exp1"),
        ("c", "dev", "exp1"),
        ("d", "confirmatory", "exp2"),
        ("e", "confirmatory", "exp1"),
    ):
        run = tmp_path / folder
        run.mkdir(parents=True)
        (run / "DONE").touch()
        config = dict(
            env_name="dog-run",
            seed=2,
            critic_num_blocks=4,
            critic_hidden_dim=1536,
            project_name=project,
            run_role=role,
        )
        if folder == "e":  # the earlier campaign, another seed
            config |= dict(seed=3, project_name="echocritic_method_c_ten_96")
        metadata = {"resolved_config": config, "identity": {"experiment": experiment}}
        (run / "run_metadata.json").write_text(json.dumps(metadata))
    found = exp3_online_jobs.find_runs([tmp_path])
    assert found == {
        ("dog-run", "D4W1536", 2): tmp_path / "a/b",
        ("dog-run", "D4W1536", 3): tmp_path / "e",
    }


def test_runner_reports_failure_and_resume(tmp_path):
    def program(code):
        return [sys.executable, "-c", f"raise SystemExit({code})"]

    def run(*codes):
        queues = [[program(c)] for c in codes]
        names = [str(i) for i in range(len(codes))]
        return exp3_online_jobs.run_together(queues, tmp_path, "t", names, [])

    assert run(0, 0) == 0
    assert run(0, EXIT_RESUME) == EXIT_RESUME
    assert run(EXIT_RESUME, 3) == 1


def test_train_stop_resume_and_exam(tmp_path):
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "MUJOCO_GL": "disabled",
        "WANDB_MODE": "disabled",
        "EXP12_JAX_CACHE_DIR": str(tmp_path / "cache"),
        "PYTHONUNBUFFERED": "1",
    }
    run_dir = tmp_path / "run"
    train = [sys.executable, "-B", "-m", "experiments.exp12.exp3_online_train"]
    train += ["--env", "dog-run", "--critic", "D2W512", "--seed", "1"]
    train += ["--run-dir", str(run_dir), "--overrides", "critic_hidden_dim=32"]
    train += ["critic_num_blocks=1", "num_env_steps=2000", "buffer.min_length=300"]
    train += ["buffer.max_length=2000", "evaluation_per_interaction_step=500"]
    train += ["logging_per_interaction_step=100", "num_eval_episodes=1"]
    process = subprocess.Popen(
        train, cwd=MAIN, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    # The first snapshot (step 100) proves the handler is installed.
    while process.poll() is None and not (run_dir / "snapshots").exists():
        pass
    process.send_signal(signal.SIGTERM)
    output = process.communicate(timeout=600)[0].decode()
    assert process.returncode == EXIT_RESUME, output
    done = subprocess.run(train, cwd=MAIN, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "resumed at step" in done.stdout
    assert (run_dir / "DONE").exists()
    assert len(list((run_dir / "snapshots").iterdir())) == 6

    script = f"""
from experiments.exp12 import exp3_exam as x
run = x.load_run({str(run_dir)!r})
arms = x.exam_arms(run, 2, 2, arms=[("base", 0.0), ("critic", 0.1), ("base", 0.0)],
                   together=2)
assert list(arms) == ["base", "critic_0.1"]
again = x.exam_arms(run, 2, 2, arms=[("critic", 0.1), ("base", 0.0)], together=1)
assert again["base"]["returns"] == arms["base"]["returns"]
assert again["critic_0.1"]["returns"] == arms["critic_0.1"]["returns"]
assert abs(arms["critic_0.1"]["applied"] - 0.1) < 0.03
record = x.exam({str(run_dir)!r}, {str(tmp_path / "exams/a.json")!r}, episodes=2,
                workers=2, decisions=5)
assert record["value"]["states"] == 10 and record["matches_saved_eval"] is not None
x.load_run({str(run_dir)!r}, {str(run_dir / "snapshots/step_000000400")!r})
"""
    done = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=MAIN,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    table = exp3_exam_report.rows(tmp_path / "exams")
    assert len(table) == len(exp3_exam.STEPS)
    means, _ = exp3_exam_report.compare(table)
    assert len(means) == len(exp3_exam.STEPS)


def test_report_pairs_small_and_large_by_seed(tmp_path):
    for critic, gain in (("D2W512", 3.0), ("D4W1536", 1.0)):
        for seed in (1, 2):
            arm = dict(returns=[0.0], discounted=[0.0], claimed=[0.0])
            arm |= dict(clipped=0.0, applied=0.05)
            arms = {"base": arm}
            for step in exp3_exam.STEPS:
                arms[f"critic_{step:g}"] = arm | {"returns": [gain]}
                arms[f"random_{step:g}"] = arm
            identity = dict(environment="dog-run", critic=critic, seed=seed)
            # Forked large runs end later than small ones: they still pair.
            identity |= dict(point="final", interaction_step=10 + len(critic) * seed)
            record = dict(identity=identity, arms=arms, steps=list(exp3_exam.STEPS))
            record |= dict(value=dict(mse_over_variance=1.0, bias=0.0))
            record["matches_saved_eval"] = None
            (tmp_path / f"{critic}_{seed}.json").write_text(json.dumps(record))
    means, wins = exp3_exam_report.compare(exp3_exam_report.rows(tmp_path))
    assert (wins["seeds advice: D2W512>D4W1536"] == 2).all()
    assert (wins["seeds"] == 2).all()
    assert len(means) == 2 * len(exp3_exam.STEPS)


@pytest.mark.parametrize("mode", ["train", "exam-new", "exam-exp1"])
def test_nrp_job_renders(mode):
    import yaml

    command = [sys.executable, "infra/nrp/exp3_online.py", mode]
    command += ["--sha", "0" * 40, "--namespace", "ns", "--runs", "/data/runs"]
    text = subprocess.run(
        command, cwd=MAIN, capture_output=True, text=True, check=True
    ).stdout
    job = yaml.safe_load(text)
    assert job["spec"]["completions"] == 24
    assert (
        f" {mode} --index"
        in job["spec"]["template"]["spec"]["containers"][0]["args"][0]
    )
