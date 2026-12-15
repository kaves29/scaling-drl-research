"""Official Exp2 (exp2-official-v1): learning branches, per-checkpoint held-out
rollout, validation buffer V and read-only supplementary TD evaluation."""
import argparse
import hashlib
import io
import json
import logging
import os
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from omegaconf import OmegaConf

from experiments.exp1 import compose_config
from experiments.exp12.envs import env_restore_state, restore_env
from experiments.exp12.heldout_data import collect_reference_test
from experiments.exp12.heldout_td import td_residuals
from experiments.exp12.official_exp1 import ENVIRONMENTS
from experiments.exp12.online_exp2 import gradient_cosine, paired_actor_intervention
from experiments.exp12.online_exp2_pilot import _branch_env, _hash, _reference_state, _replay_hash, _seed
from experiments.exp12.trainer import Exp12Trainer
from experiments.online_exp2 import OnlineExp2
from scale_rl.agents.sac.sac_agent import _sample_sac_actions
from scale_rl.buffers import create_buffer
from utils.atomic_io import atomic_write_bytes, atomic_write_text

PROTOCOL = "exp2-official-v1"
LOG = logging.getLogger(__name__)
BUFFER_FIELDS = {"observation": "_observations", "action": "_actions", "reward": "_rewards",
                 "terminated": "_terminateds", "next_observation": "_next_observations"}


def wandb_run_id(identity, kind):
    """Deterministic so every job slice resumes the same W&B run."""
    key = f"{PROTOCOL}:{identity['environment']}:{identity['seed']}:{identity['reference_regime']}:{kind}"
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def gaps(td):
    """td maps D, V, H to mean squared TD error."""
    return {"gap1": td["V"] / td["D"], "gap2": td["H"] / td["V"]}


def _sample(arrays, size, rng):
    count = len(arrays["observation"])
    indices = rng.choice(count, size, replace=False)
    return {k: np.asarray(arrays[k][indices]) for k in BUFFER_FIELDS}


def _load_heldout(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in (*BUFFER_FIELDS, "truncated", "reward_to_go", "complete")}


def normalized_mse(mse, returns):
    """mse / var(G); NaN with a warning when G is (near-)constant, so the run continues."""
    with np.errstate(divide="ignore", invalid="ignore"):
        value = float(np.float64(mse) / np.var(returns))
    if not np.isfinite(value):
        LOG.warning("Monte Carlo nmse undefined: return variance %r; logged as NaN", float(np.var(returns)))
        return float("nan")
    return value


def mc_returns(reward, terminated, truncated, bootstrap, gamma):
    """Discounted return within each episode of a contiguous rollout. A truncated
    episode or the rollout end adds gamma * bootstrap; a terminated episode adds 0."""
    returns = np.empty(len(reward))
    running = 0.0
    for t in range(len(reward) - 1, -1, -1):
        if terminated[t]:
            running = 0.0
        elif truncated[t] or t == len(reward) - 1:
            running = bootstrap[t]
        running = reward[t] + gamma * running
        returns[t] = running
    return returns


def _buffer_arrays(buffer):
    n = buffer._num_in_buffer
    return {k: getattr(buffer, name)[:n] for k, name in BUFFER_FIELDS.items()}


class OfficialExp2(OnlineExp2):
    protocol = PROTOCOL
    validated_branch_raw_steps = 5000
    conditions = (("small", "learning"), ("large", "learning"))

    def __init__(self, cfg, root):
        super().__init__(cfg, root)
        self._writer = self._pending = None
        p = self.cfg.online_exp2
        if p.get("protocol") != PROTOCOL or not self.pilot:
            raise ValueError("official Exp2 requires the exp2-official-v1 profile")
        if int(self.cfg.n_step) != 1:
            raise ValueError("official TD diagnostics require n_step=1")
        self.identity = {"environment": self.cfg.env_name, "seed": int(self.cfg.seed),
                         "reference_regime": p.reference_regime}
        self.wandb_ids = {kind: wandb_run_id(self.identity, kind) for kind in ("primary", "supplementary")}
        trainer = self.trainer
        trainer._attach_logger = lambda run_id=None: Exp12Trainer._attach_logger(
            trainer, self.wandb_ids["primary"])
        self.supplementary_run = None
        source_dir = Path(__file__).parent
        self.source_hash = hashlib.sha256(self.source_hash.encode() + b"".join(
            (source_dir / name).read_bytes() for name in
            ("official_exp2.py", "official_exp2_queue.py", "heldout_data.py", "heldout_td.py"))).hexdigest()
        # V: same reference actor and exploration, separate env seed, never sampled for training.
        self.validation_every = int(p.validation_every)
        buffer_cfg = OmegaConf.to_container(self.cfg.buffer, resolve=True)
        buffer_cfg["max_length"] = int(p.training_interactions) // self.validation_every + 1
        self.validation = create_buffer(observation_space=trainer.train_env.observation_space,
                                        action_space=trainer.train_env.action_space, **buffer_cfg)
        self.validation.reset()
        seed = _seed(PROTOCOL, "validation", *self.identity.values())
        self.validation_env = _branch_env(self.cfg, seed)
        self.validation_env.action_space.seed(seed)
        self.validation_obs = None
        self.validation_key = jax.random.PRNGKey(seed)

    def _probe(self, check):
        pass  # no plasticity probe in the official protocol

    def _normalize(self, values):
        agent = self.trainer.agent
        return agent._normalize(values) if hasattr(agent, "_normalize") else values

    def _on_step(self, trainer):
        if trainer.interaction_step % self.validation_every:
            return
        env, np_state, py_state = self.validation_env, np.random.get_state(), random.getstate()
        try:
            if self.validation_obs is None:
                self.validation_obs, _ = env.reset()
            obs = self.validation_obs
            if trainer.buffer.can_sample():
                self.validation_key, action = _sample_sac_actions(
                    self.validation_key, trainer._sac_agent.actor, jnp.asarray(self._normalize(obs)), 1.0)
                action = np.asarray(action)
            else:
                action = env.action_space.sample()
            next_obs, reward, term, trunc, info = env.step(action)
            ended = bool(term[0] or trunc[0])
            final = np.array(next_obs, copy=True)
            if ended and "final_observation" in info:
                final[0] = info["final_observation"][0]
            self.validation.add({"observation": obs, "action": action, "reward": reward,
                                 "terminated": term, "truncated": trunc, "next_observation": final})
            if ended and "final_observation" not in info:
                next_obs, _ = env.reset()
            self.validation_obs = next_obs
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)

    def _state_hashes(self, trainer):
        return {
            "reference": _reference_state(trainer),
            "shadows": {n: (_hash(s.critic), _hash(s.target)) for n, s in self.shadows.items()},
            "numpy_rng": hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
            "python_rng": hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
            "shadow_key": np.asarray(self.key).tobytes().hex(),
            "diagnostic_rng": json.dumps(self.diagnostic_rng.bit_generator.state, sort_keys=True),
            "validation": _replay_hash(self.validation),
        }

    def _td_args(self, trainer):
        sac = trainer._sac_agent
        return sac.actor, sac.temperature, float(trainer.cfg.gamma), bool(trainer.cfg.agent.critic_use_cdq)

    def _prepare(self, batch):
        batch = dict(batch)
        batch["observation"] = self._normalize(batch["observation"])
        batch["next_observation"] = self._normalize(batch["next_observation"])
        return batch

    def _heldout_metrics(self, trainer, heldout, check):
        """Primary held-out diagnostics and per-sample arrays, as in exp2-heldout-v1."""
        seed = _seed(PROTOCOL, "heldout-diagnostic", *self.identity.values(), check)
        rng = np.random.default_rng(seed)
        size = min(256, len(heldout["observation"]), len(trainer.buffer))
        indices = rng.choice(len(heldout["observation"]), size, replace=False)
        train_indices = rng.choice(len(trainer.buffer), size, replace=False)
        test = self._prepare({k: heldout[k][indices] for k in BUFFER_FIELDS})
        train = self._prepare({k: v[train_indices] for k, v in _buffer_arrays(trainer.buffer).items()})
        obs = self._prepare(heldout)["observation"]
        actor, temperature, gamma, twin = self._td_args(trainer)
        key = jax.random.PRNGKey(seed)
        train_res = td_residuals(actor, temperature, self.shadows, train, key, gamma, 1, twin)
        test_res = td_residuals(actor, temperature, self.shadows, test, key, gamma, 1, twin)
        _, records = paired_actor_intervention(actor, temperature, self.shadows,
                                               test["observation"], key, twin)
        metrics = {
            "heldout/gradient_cosine": gradient_cosine(records["small"]["gradient"], records["large"]["gradient"]),
            "heldout/update_cosine": gradient_cosine(records["small"]["parameter_delta"],
                                                     records["large"]["parameter_delta"]),
        }
        complete = heldout["complete"].astype(bool)
        arrays = {"indices": indices, "train_indices": train_indices,
                  "reward_to_go": heldout["reward_to_go"], "complete": complete}
        for name in ("small", "large"):
            critic = self.shadows[name].critic
            prediction = np.concatenate([np.asarray(
                jnp.minimum(*q) if twin else q).reshape(-1) for q in (
                critic(observations=jnp.asarray(obs[i:i + 256]), actions=jnp.asarray(heldout["action"][i:i + 256]))
                for i in range(0, len(obs), 256))])
            arrays.update({f"prediction_{name}": prediction, f"{name}_train_td_residual": train_res[name],
                           f"{name}_heldout_td_residual": test_res[name]})
            for field in ("gradient", "parameter_delta"):
                arrays[f"{name}_{field}"] = np.asarray(ravel_pytree(records[name][field])[0])
            metrics[f"heldout/{name}_train_td_mse"] = float(np.mean(train_res[name] ** 2))
            metrics[f"heldout/{name}_test_td_mse"] = float(np.mean(test_res[name] ** 2))
            metrics[f"heldout/{name}_gradient_norm"] = float(records[name]["gradient_norm"])
            metrics[f"heldout/{name}_delta_norm"] = float(records[name]["delta_norm"])
            if complete.any():  # pilot convention: omitted when no episode terminated
                metrics[f"heldout/{name}_reward_return_mse_complete"] = float(
                    np.mean((prediction[complete] - heldout["reward_to_go"][complete]) ** 2))
        if not all(np.all(np.isfinite(v)) for k, v in arrays.items() if k not in ("indices", "train_indices")):
            raise ValueError("nonfinite official diagnostic array")
        return metrics, arrays

    def _supplementary_metrics(self, trainer, heldout, check):
        """Read-only TD error on equal-sized D, V and H batches; own and common target."""
        seed = _seed(PROTOCOL, "supplementary", *self.identity.values(), check)
        rng = np.random.default_rng(seed)
        sources = {"D": _buffer_arrays(trainer.buffer), "V": _buffer_arrays(self.validation), "H": heldout}
        size = min(256, *(len(s["observation"]) for s in sources.values()))
        batches = {name: self._prepare(_sample(source, size, rng)) for name, source in sources.items()}
        actor, temperature, gamma, twin = self._td_args(trainer)
        key = jax.random.PRNGKey(seed)
        reference_target = trainer._sac_agent._target_critic
        versions = {
            "own": self.shadows,
            "common": {n: SimpleNamespace(critic=s.critic, target=reference_target)
                       for n, s in self.shadows.items()},
        }
        metrics = {"supplementary/batch_size": size}
        for version, critics in versions.items():
            td = {name: td_residuals(actor, temperature, critics, batch, key, gamma, 1, twin)
                  for name, batch in batches.items()}
            for critic in ("small", "large"):
                mse = {name: float(np.mean(td[name][critic] ** 2)) for name in batches}
                prefix = f"supplementary/{version}/{critic}/"
                metrics.update({prefix + "td_" + name: value for name, value in mse.items()})
                metrics.update({prefix + name: value for name, value in gaps(mse).items()})
        return metrics

    def _mc_metrics(self, trainer, heldout, predictions, check):
        """Truncated Monte Carlo return error on H; cut-offs bootstrap with the
        reference target critic and actor, as in the common-target TD."""
        actor, temperature, gamma, twin = self._td_args(trainer)
        nxt = jnp.asarray(self._prepare(heldout)["next_observation"])
        dist = actor(observations=nxt)
        action = dist.sample(seed=jax.random.PRNGKey(_seed(PROTOCOL, "mc", *self.identity.values(), check)))
        next_q = trainer._sac_agent._target_critic(observations=nxt, actions=action)
        next_q = jnp.minimum(*next_q) if twin else next_q
        bootstrap = np.asarray(next_q.reshape(-1) - temperature() * dist.log_prob(action).reshape(-1))
        terminated = heldout["terminated"].reshape(-1).astype(bool)
        returns = mc_returns(heldout["reward"].reshape(-1), terminated,
                             heldout["truncated"].reshape(-1).astype(bool), bootstrap, gamma)
        metrics, arrays = {}, {"mc_return": returns, "mc_bootstrap": bootstrap}
        for name in ("small", "large"):
            mse = float(np.mean((predictions[name] - returns) ** 2))
            nmse = normalized_mse(mse, returns)
            metrics.update({f"supplementary/mc/{name}/mse": mse, f"supplementary/mc/{name}/nmse": nmse})
            arrays[f"mc_nmse_{name}"] = np.asarray(nmse)
        return metrics, arrays

    def _log_supplementary(self, metrics):
        import wandb

        if wandb.run is None:
            return
        if self.supplementary_run is None:
            # create_new keeps the primary run as wandb.run for the pilot branch logging.
            self.supplementary_run = wandb.init(
                project=self.cfg.online_exp2.supplementary_project, id=self.wandb_ids["supplementary"],
                resume="allow", reinit="create_new", name=self.trainer.run_name + "_" + self.identity["reference_regime"],
                config={**self.identity, "protocol": PROTOCOL, "primary_run_id": self.wandb_ids["primary"],
                        "source_commit": self.source_commit, "config_sha256": self.config_hash})
        self.supplementary_run.log(metrics)

    def _drain(self):
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def _write_records(self, build):
        if self._writer is None:
            return super()._write_records(build)
        self._drain()  # One outstanding interaction, in update order.
        self._pending = self._writer.submit(super()._write_records, build)

    def _checkpoint(self, trainer):
        self._drain()
        check = trainer.raw_env_steps
        directory = self.root / "official" / f"raw_{check:08d}"
        directory.mkdir(parents=True, exist_ok=True)
        before = json.loads(json.dumps(self._state_hashes(trainer)))  # JSON-comparable on resume
        dataset = {**self.identity, "checkpoint": check, "actor_sha256": _hash(trainer._sac_agent.actor.params)}
        heldout_path = directory / "heldout.npz"
        heldout_sha = collect_reference_test(self.cfg, trainer, dataset, heldout_path,
                                             int(self.cfg.online_exp2.heldout_raw_steps), PROTOCOL, (check,))
        if json.loads(json.dumps(self._state_hashes(trainer))) != before:
            raise ValueError("held-out collection modified training state")
        metrics_path = directory / "metrics.json"
        fresh = not metrics_path.exists()
        if not fresh:
            record = json.loads(metrics_path.read_text())
            if record["heldout_sha256"] != heldout_sha or record["state"] != before:
                raise ValueError("official diagnostic resume mismatch")
        else:
            heldout = _load_heldout(heldout_path)
            primary, arrays = self._heldout_metrics(trainer, heldout, check)
            mc, mc_arrays = self._mc_metrics(
                trainer, heldout, {n: arrays["prediction_" + n] for n in ("small", "large")}, check)
            arrays.update(mc_arrays)
            record = {"heldout_sha256": heldout_sha, "state": before, "primary": primary,
                      "supplementary": {**self._supplementary_metrics(trainer, heldout, check), **mc}}
            if json.loads(json.dumps(self._state_hashes(trainer))) != before:
                raise ValueError("official diagnostics modified training state")
            if not all(np.isfinite(v) for part in ("primary", "supplementary") for k, v in record[part].items()
                       if not k.endswith("/mc/small/nmse") and not k.endswith("/mc/large/nmse")):
                raise ValueError("nonfinite official diagnostic")
            # Pilot exp2-heldout-v1 per-checkpoint format; written before metrics.json marks completion.
            arrays.update(dataset_sha256=np.asarray(heldout_sha), checkpoint=np.asarray(check),
                          checkpoint_identity=np.asarray(dataset["actor_sha256"]),
                          metrics_json=np.asarray(json.dumps(primary, allow_nan=False)))
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            atomic_write_bytes(directory / "diagnostics.npz", buffer.getvalue())
            # NaN is allowed only for the undefined MC nmse; everything else passed the finiteness check.
            atomic_write_text(metrics_path, json.dumps(record, sort_keys=True))
            import wandb

            # Logged only when freshly computed, so a resumed checkpoint is never logged twice.
            if wandb.run is not None:
                wandb.log({**record["primary"], "heldout/checkpoint_raw_steps": check})
            self._log_supplementary({**record["supplementary"], "supplementary/checkpoint_raw_steps": check})
        self.rows.append({"type": "official_diagnostic", **self.identity, "checkpoint": check,
                          "heldout_sha256": heldout_sha, **record["primary"],
                          # online_exp2.jsonl forbids NaN: an undefined nmse is stored as null there.
                          **{k: None if v != v else v for k, v in record["supplementary"].items()}})
        super()._checkpoint(trainer)

    def _save_shadow(self, path):
        self._drain()
        super()._save_shadow(path)
        log = self.root / "shadow_updates.jsonl"
        with log.open("ab") as stream:
            os.fsync(stream.fileno())
            offset = stream.tell()
        data = pickle.dumps({"shadow_log_bytes": offset, "validation": self.validation, "env": env_restore_state(self.validation_env),
                             "observation": self.validation_obs, "key": np.asarray(self.validation_key),
                             "wandb_ids": self.wandb_ids}, protocol=pickle.HIGHEST_PROTOCOL)
        atomic_write_bytes(path / "official_exp2.pkl", data)
        manifest_path = path / "online_exp2_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(protocol=PROTOCOL, official_sha256=hashlib.sha256(data).hexdigest(),
                        wandb_ids=self.wandb_ids)
        atomic_write_text(manifest_path, json.dumps(manifest, sort_keys=True))

    def restore(self, path, **kwargs):
        super().restore(path, **kwargs)
        manifest = json.loads((path / "online_exp2_manifest.json").read_text())
        data = (path / "official_exp2.pkl").read_bytes()
        if manifest.get("protocol") != PROTOCOL or manifest.get("official_sha256") != hashlib.sha256(data).hexdigest():
            raise ValueError("official Exp2 checkpoint identity mismatch")
        state = pickle.loads(data)
        if state["wandb_ids"] != self.wandb_ids:
            raise ValueError("official Exp2 W&B identity mismatch")
        self.validation = state["validation"]
        restore_env(self.validation_env, state["env"])
        self.validation_obs = state["observation"]
        if self.validation_obs is not None:
            # Restore NumPy's native dtype object so pickle memoization in
            # the one-step replay fingerprint matches a fresh environment.
            obs = np.empty(self.validation_obs.shape, dtype=self.validation_obs.dtype.str)
            np.copyto(obs, self.validation_obs, casting="no")
            self.validation_obs = obs
        self.validation_key = jnp.asarray(state["key"])
        if "shadow_log_bytes" in state:
            self._recover_log(state["shadow_log_bytes"])
        if self.source_mismatch:
            self._record_source_mismatch()

    def _recover_log(self, offset):
        # The published state owns exactly this prefix. Preserve uncommitted
        # evidence separately before replaying updates after a crash.
        import shutil
        import tempfile

        path = self.root / "shadow_updates.jsonl"
        if not path.exists() and offset == 0:
            return
        with path.open("r+b") as stream:
            size = stream.seek(0, os.SEEK_END)
            if size < offset:
                raise ValueError("shadow log shorter than published checkpoint")
            if size > offset:
                stream.seek(offset)
                with tempfile.NamedTemporaryFile(dir=self.root, prefix="uncommitted-", delete=False) as tail:
                    shutil.copyfileobj(stream, tail)
                    tail.flush()
                    os.fsync(tail.fileno())
                stream.truncate(offset)
                os.fsync(stream.fileno())

    def _record_source_mismatch(self):
        """Durable record of an allowed resume under another commit; the first entry stays the original source."""
        path = self.root / "source_history.json"
        history = json.loads(path.read_text()) if path.is_file() else [
            {"source_commit": self.source_mismatch["saved_source_commit"],
             "source_sha256": self.source_mismatch["saved_source_sha256"], "checkpoint": 0}]
        check = int(self.trainer.raw_env_steps)
        history.append({"source_commit": self.source_commit, "source_sha256": self.source_hash, "checkpoint": check})
        atomic_write_text(path, json.dumps(history, sort_keys=True))
        self.rows.append({"type": "source_mismatch_resume", **self.identity, "checkpoint": check,
                          **self.source_mismatch, "running_source_commit": self.source_commit,
                          "running_source_sha256": self.source_hash})
        import wandb

        if wandb.run is not None:
            commits = [entry["source_commit"] for entry in history]
            wandb.config.update({"source_commits": commits}, allow_val_change=True)
            wandb.run.summary["source_commits"] = commits

    def run(self):
        try:
            from experiments.exp12.state import latest_state_dir
            if latest_state_dir(self.root / "state") is None:
                self._recover_log(0)
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as writer:
                self._writer = writer
                try:
                    super().run()
                finally:
                    self._writer = None
                    self._drain()
        finally:
            self.validation_env.close()
            if self.supplementary_run is not None:
                self.supplementary_run.finish()


def compose_official_config(identity):
    from experiments.exp12.official_exp2_queue import schedule

    group = dict(ENVIRONMENTS)[identity["environment"]]
    steps = [f"online_exp2.{k}={json.dumps(v)}" for k, v in schedule(identity["environment"]).items()]
    return compose_config(str(Path(__file__).parents[2] / "configs"),
                          "online_exp2_official_" + identity["reference_regime"],
                          ["env=" + group, "env_name=" + identity["environment"],
                           "seed=" + str(identity["seed"]), *steps], allow_pilot=True)


def bind_output(root, identity):
    """Refuse to resume a directory that belongs to another run or protocol."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "official_protocol.json"
    binding = {"protocol": PROTOCOL, "identity": identity}
    if marker.is_file():
        if json.loads(marker.read_text()) != binding:
            raise ValueError("output directory belongs to another run or protocol")
    elif (root / "state").exists():
        raise ValueError("unbound state in output directory")
    else:
        atomic_write_text(marker, json.dumps(binding, sort_keys=True))


def use_offline_wandb_if_unavailable():
    netrc = Path.home() / ".netrc"
    if not os.environ.get("WANDB_API_KEY") and not (netrc.is_file() and "api.wandb.ai" in netrc.read_text()):
        os.environ.setdefault("WANDB_MODE", "offline")


def configure_runtime():
    from experiments.exp12.precision import set_matmul_precision, configure_compilation_cache

    set_matmul_precision()
    # Only use an explicitly selected trusted cache, isolated by GPU model.
    if os.environ.get("EXP12_JAX_CACHE_ROOT"):
        configure_compilation_cache()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", type=json.loads, required=True)
    args = parser.parse_args()
    from experiments.exp12.official_exp2_queue import identities

    if args.identity not in identities():
        raise ValueError("identity outside the official Exp2 run list")
    use_offline_wandb_if_unavailable()
    configure_runtime()
    root = args.output.resolve()
    bind_output(root, args.identity)
    OfficialExp2(compose_official_config(args.identity), str(root)).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
