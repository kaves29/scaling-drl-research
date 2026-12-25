"""Run isolated Pilot 2 branches from an already verified and restored parent."""
import fcntl
import hashlib
import copy
import io
import json
import os
import pickle
import random
from contextlib import contextmanager, ExitStack
from pathlib import Path

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from experiments.exp12.envs import env_restore_state, restore_env
from experiments.exp12.exp3_pilot2_design import (
    BRANCHES, CHECKPOINT_UPDATES, FROZEN_GRADIENT_INTERVAL, MATCHED_PAIR_END, RAW_STEPS, RETURN_MARKERS,
)
from experiments.exp12.exp3_pilot2_journal import BranchJournal
from experiments.exp12.exp3_pilot2_unified_contract import UNIFIED_PROTOCOLS
from experiments.exp12.exp3_pilot2_wandb import publish_group
from experiments.exp12.exp3_pilot2_updates import gradient_diagnostics, update_group
from experiments.exp12.online_exp2_diagnostic import ActorUpdateSchedule
from experiments.exp12.online_exp2_pilot import (
    MODELS, _branch_env, _clone_agent, _restore_models, _seed, frozen_normalizer,
)
from utils.atomic_io import atomic_write_bytes
from scale_rl.buffers import create_buffer
from scale_rl.envs.wrappers.repeat_action import executed_raw_steps, limit_raw_steps


def heldout_diagnostic_batch(reference, checkpoint_updates=CHECKPOINT_UPDATES):
    path = Path(reference.heldout_path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference.heldout_sha:
            raise ValueError("Pilot 2 held-out diagnostic archive hash mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            identity = {"protocol": "exp2-heldout-v1", "parent": reference.parent, "raw_steps": 5000}
            expected = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            if str(data["identity_sha256"]) != expected or json.loads(str(data["identity_json"])) != identity:
                raise ValueError("Pilot 2 held-out diagnostic archive parent mismatch")
            obs = np.asarray(data["observation"])
    seed = int.from_bytes(hashlib.sha256(
        f"{reference.heldout_sha}:{checkpoint_updates}".encode()).digest()[:4], "little")
    indices = np.random.default_rng(seed).choice(len(obs), min(256, len(obs)), replace=False)
    return np.ascontiguousarray(obs[indices]), jax.random.PRNGKey(seed)


class Branch:
    def __init__(self, ref, size, seed, horizon, previous):
        self.agent, self.sac = _clone_agent(ref.trainer, ref.shadows[size])
        self.prefix = None
        self.seed = seed
        self.numpy_rng = np.random.RandomState(seed).get_state()
        self.python_rng = random.Random(seed).getstate()
        self.env = None
        try:
            with self.random_state():
                self.env = _branch_env(ref.cfg, seed)
                self.env.action_space.seed(seed)
                self.observation, _ = self.env.reset()
            self.schedule = ActorUpdateSchedule(ref.cfg.updates_per_interaction_step,
                                                ref.trainer.update_counter)
            self.raw = self.ticks = self.interactions = 0
            self.episode_return = 0.
            self.episodes = []
            self.calibration = None
            if previous is not None:
                self.restore(previous, horizon)
            else:
                cfg = dict(ref.cfg.buffer)
                cfg["max_length"] = min(cfg["max_length"], horizon + cfg["n_step"])
                self.replay = create_buffer(observation_space=self.env.observation_space,
                                            action_space=self.env.action_space, **cfg)
                self.replay.reset()
        except BaseException:
            if self.env is not None:
                self.env.close()
            raise

    @contextmanager
    def random_state(self):
        external_np, external_py = np.random.get_state(), random.getstate()
        try:
            np.random.set_state(self.numpy_rng)
            random.setstate(self.python_rng)
            yield
        finally:
            self.numpy_rng, self.python_rng = np.random.get_state(), random.getstate()
            np.random.set_state(external_np)
            random.setstate(external_py)

    def restore(self, state, horizon):
        for key in ("raw", "ticks", "interactions", "episode_return", "episodes", "observation",
                    "numpy_rng", "python_rng", "replay", "calibration"):
            setattr(self, key, state[key])
        if not 0 <= self.interactions <= self.raw <= horizon or self.ticks < 0:
            raise ValueError("invalid Pilot 2 counters")
        self.schedule = ActorUpdateSchedule.from_state_dict(state["schedule"])
        if "models" in state:  # a shared warmup state never carries critic-sized models
            _restore_models(self.sac, state["models"])
        self.sac._rng = jnp.asarray(state["jax_rng"])
        if hasattr(self.agent, "obs_rms"):
            self.agent.obs_rms = state["obs_rms"]
        with self.random_state():
            restore_env(self.env, state["env"])

    def warmup_key(self):
        # Everything that determines pre-update collection. Models are excluded:
        # nothing updates them before the replay minimum, and critics differ by size.
        actor = flax.serialization.to_bytes(self.sac.actor.params)
        return hashlib.sha256(pickle.dumps((
            self.seed, self.observation.tobytes(), self.numpy_rng, self.python_rng,
            np.asarray(self.sac._rng).tobytes(), actor, self.schedule.state_dict(),
            pickle.dumps(getattr(self.agent, "obs_rms", None)),
            pickle.dumps(env_restore_state(self.env)), self.replay._min_length,
            self.replay._max_length))).hexdigest()

    def snapshot(self):
        models = {}
        for name in MODELS:
            model = getattr(self.sac, name)
            # The source restore canonicalizes Python integer counters to JAX
            # integer arrays. Use the same encoding on uninterrupted snapshots.
            canonical = model.replace(update_step=jnp.asarray(model.update_step))
            models[name] = flax.serialization.to_bytes(canonical)
        return dict(raw=self.raw, ticks=self.ticks, interactions=self.interactions, calibration=self.calibration,
                    episode_return=self.episode_return, episodes=self.episodes,
                    observation=self.observation, numpy_rng=self.numpy_rng, python_rng=self.python_rng,
                    replay=self.replay, schedule=self.schedule.state_dict(), models=models,
                    jax_rng=np.asarray(self.sac._rng), obs_rms=getattr(self.agent, "obs_rms", None),
                    env=env_restore_state(self.env))

    def _sample(self, before):
        # Fresh clones start with the same actor, key and normalizer. Stop
        # sharing permanently at the first different input or optimizer tick.
        tape = self.prefix
        if self.ticks:
            self.prefix = tape = None
        if tape is not None and self.interactions < len(tape):
            observation, action, key = tape[self.interactions]
            if (before.shape == observation.shape and before.dtype == observation.dtype
                    and before.tobytes() == observation.tobytes()):
                if hasattr(self.agent, "obs_rms"):
                    self.agent.obs_rms.update(before.copy())
                self.sac._rng = key
                return action.copy()
            self.prefix = tape = None
        action = self.agent.sample_actions(self.interactions + 1,
                                           {"next_observation": before.copy()}, training=True)
        if tape is not None:
            tape.append((before.copy(), action.copy(), self.sac._rng))
        return action

    def collect(self, boundary):
        with self.random_state():
            before = self.observation.copy()
            # Held-out Exp2 branch collection uses its restored stochastic actor
            # throughout replay warmup. Every measured episode is on-policy.
            action = self._sample(before)
            limit_raw_steps(self.env, boundary - self.raw)
            after, reward, term, trunc, info = self.env.step(action)
            increment = executed_raw_steps(self.env)
            if not 0 < increment <= boundary - self.raw:
                raise ValueError("invalid branch environment raw-step count")
            if not all(np.isfinite(x).all() for x in (after, reward, action)):
                raise ValueError("nonfinite branch transition")
            self.raw += increment
            self.interactions += 1
            self.episode_return += float(reward[0])
            ended = bool(term[0] or trunc[0])
            successor = after.copy()
            if ended and "final_observation" in info:
                successor[0] = info["final_observation"][0]
            self.replay.add(dict(observation=before, action=action, reward=reward,
                                 terminated=term, truncated=trunc, next_observation=successor))
            self.observation = after
            row = dict(raw_steps=self.raw, raw_increment=increment, interaction=self.interactions,
                       reward=float(reward[0]), terminated=bool(term[0]), truncated=bool(trunc[0]))
            if ended:
                row["episode_return"] = self.episode_return
                self.episodes.append(self.episode_return)
                self.episode_return = 0.
                if "final_observation" not in info:
                    self.observation, _ = self.env.reset()
            return row, self.schedule.advance() if self.replay.can_sample() else 0

    def batch(self):
        with self.random_state():
            batch = self.replay.sample()
        if hasattr(self.agent, "_normalize"):
            for field in ("observation", "next_observation"):
                batch[field] = self.agent._normalize(batch[field])
        return batch


def _control_observations(branches, path, normalize):
    for branch in branches:
        if branch.calibration is None:
            count = min(256, branch.replay._min_length)
            if not branch.replay.can_sample() or len(branch.replay) < count:
                raise ValueError("insufficient branch-owned calibration observations")
            branch.calibration = branch.replay._observations[:count].copy()
    first = branches[0].calibration
    def identical(other):
        return first.shape == other.shape and first.dtype == other.dtype and first.tobytes() == other.tobytes()
    if any(not identical(branch.calibration) for branch in branches[1:]):
        raise ValueError("paired pre-update branch calibration observations differ")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _check_calibration(path, first, identical)
    return jnp.asarray(normalize(first) if normalize else first), hashlib.sha256(first.tobytes()).hexdigest()


def _check_calibration(path, first, identical):
    if path.exists():
        if not identical(np.load(path, allow_pickle=False)):
            raise ValueError("branch pre-update calibration differs from the parent group")
    else:
        out = io.BytesIO()
        np.save(out, first, allow_pickle=False)
        atomic_write_bytes(path, out.getvalue())


WARMUP_CACHE = "warmup_cache.pkl"


def _load_warmup(path, branches, horizon):
    """Adopt another group's identical pre-update collection, or return None."""
    if os.getenv("PILOT2_WARMUP_CACHE", "1") != "1" or not path.exists():
        return None
    data = path.read_bytes()
    cache = pickle.loads(data)
    if any(branch.warmup_key() != cache["key"] for branch in branches):
        print("WARMUP_CACHE_MISMATCH", path, flush=True)
        return None
    for branch in branches:
        # Each branch gets private copies of replay, statistics and environment state.
        branch.restore(pickle.loads(data)["state"], horizon)
    return cache["rows"]


def _group_list():
    groups = [[branch] for branch in BRANCHES if branch[3] != "matched"]
    for mode in ("learning", "frozen"):
        groups.append([branch for branch in BRANCHES if branch[2:] == (mode, "matched")])
    return groups


def _claimed_groups(output, groups, binding):
    # A killed supervisor can leave a child briefly alive. Never let a new
    # assignment and the orphan publish the same pointer concurrently.
    for group in groups:
        names = ["-".join(map(str, branch)) for branch in group]
        path = Path(output) / "__".join(names)
        path.mkdir(parents=True, exist_ok=True)
        with (path / ".writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield group, names, BranchJournal(path, dict(binding, branches=group))


def run_parent(reference, binding, output, *, wandb_entity,
               checkpoint_requested=lambda: False, horizon=RAW_STEPS, save_every=None, groups=None):
    """Return True after all groups finish, False on a checkpointed interruption.

    The saved held-out archive supplies diagnostic measurements only. All training replay
    is populated by the branch. Binding includes the parent and runner source.
    """
    from experiments.exp12.exp3_pilot2_unified_contract import evaluation_step
    step = evaluation_step(reference, binding)
    required = ("source_commit", "parent", "checkpoint_sha256", "heldout_sha256")
    if any(not binding.get(key) for key in required) or binding["heldout_sha256"] != reference.heldout_sha:
        raise ValueError("missing or incompatible Pilot 2 parent binding")
    if save_every is None:
        # Stop requests and group completion still flush synchronously. Only
        # intermediate unified snapshots change, never the raw record cadence.
        save_every = 1000 if binding.get("protocol") in UNIFIED_PROTOCOLS else 100
    if not 0 < horizon <= RAW_STEPS or save_every < 1:
        raise ValueError("invalid Pilot 2 horizon or checkpoint cadence")
    if binding["parent"] != reference.parent:
        raise ValueError("restored reference parent mismatch")
    obs, diagnostic_key = heldout_diagnostic_batch(reference, step)
    if obs.ndim != 2 or not len(obs) or not np.isfinite(obs).all():
        raise ValueError("invalid Pilot 2 calibration observations")
    normalize, normalizer_hash = frozen_normalizer(reference.trainer.agent)
    diagnostic_hash = hashlib.sha256(obs.tobytes()).hexdigest()
    diagnostic_observations = jnp.asarray(normalize(obs) if normalize else obs)
    source_files = sorted(Path(__file__).parent.glob("exp3_pilot2_*.py"))
    code_hashes = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in source_files}
    branch_training = dict(replay="new_branch_transitions_only", collection="stochastic_parent_actor",
                           warmup_transitions=int(reference.cfg.buffer.min_length),
                           updates_per_interaction=float(reference.cfg.updates_per_interaction_step),
                           temperature="source_sac_update", normalization="source_agent_wrapper",
                           matched_pair_end=MATCHED_PAIR_END)
    binding = dict(binding, horizon=horizon, settings=branch_training, code_sha256=code_hashes,
                   heldout_diagnostic_sha256=diagnostic_hash,
                   heldout_diagnostic_shape=list(obs.shape), heldout_diagnostic_dtype=str(obs.dtype),
                   kl_calibration="first_pre_update_branch_transitions",
                   normalizer_sha256=normalizer_hash, diagnostic_key=np.asarray(diagnostic_key).tolist())
    control_path = Path(output) / "branch_calibration.npy"
    trainer = reference.trainer
    seed = _seed("exp3-pilot2", json.dumps(binding["parent"], sort_keys=True))
    saved = {s: reference.shadows[s].critic for s in ("small", "large")}
    prefix = [] if os.getenv("PILOT2_SHARED_PREFIX") == "1" else None
    gradient_cache = {}
    selected = _group_list() if groups is None else groups
    for group, names, journal in _claimed_groups(output, selected, binding):
        pilot, _, mode, rule = group[0]
        previous = journal.restore()
        if previous and previous["complete"]:
            if max(state["raw"] for state in previous["branches"]) != horizon:
                raise ValueError("completed branch ended before its horizon")
            if wandb_entity is not None:
                publish_group(journal, wandb_entity)
            continue
        if checkpoint_requested():
            return False
        with ExitStack() as stack:
            branches = []
            for index, (_, size, _, _) in enumerate(group):
                state = previous["branches"][index] if previous else None
                branch = Branch(reference, size, seed, horizon, state)
                if state is None:
                    branch.prefix = prefix
                stack.callback(branch.env.close)
                branches.append(branch)
            fresh = previous is None
            del previous
            kl_caches = [{} for _ in branches]
            control_obs = control_hash = None
            rows = []
            cache_path = Path(output) / WARMUP_CACHE
            warm_rows = None
            if fresh:
                key = branches[0].warmup_key()
                shared = _load_warmup(cache_path, branches, horizon)
                if shared is None and os.getenv("PILOT2_WARMUP_CACHE", "1") == "1":
                    warm_rows = []  # this group produces the shared warmup
                for base in shared or ():
                    for branch, spec, name in zip(branches, group, names):
                        row = dict(copy.deepcopy(base), branch=name)
                        if pilot == "B" and row["raw_steps"] % FROZEN_GRADIENT_INTERVAL == 0:
                            row["gradients"] = gradient_diagnostics(
                                trainer._sac_agent.actor, trainer._sac_agent.temperature, saved,
                                diagnostic_observations, diagnostic_key, branch.sac._cfg.critic_use_cdq,
                                checkpoint_cache=gradient_cache,
                                own_critic=branch.sac.critic if mode == "learning" else None,
                                own_size=spec[1])
                        rows.append(row)
            # MATCHED_PAIR_END; dog-run and humanoid-run pairs always reach the horizon together.
            while all(b.raw < horizon for b in branches):
                counts, records = [], []
                for branch in branches:
                    interval = (branch.raw // FROZEN_GRADIENT_INTERVAL + 1) * FROZEN_GRADIENT_INTERVAL
                    row, count = branch.collect(min(interval, horizon))
                    counts.append(count)
                    records.append(row)
                if len(set(counts)) != 1:
                    raise ValueError("matched branch actor update schedules differ")
                for row in records:
                    row["updates"] = []
                if counts[0] and control_obs is None:
                    control_obs, control_hash = _control_observations(branches, control_path, normalize)
                for _ in range(counts[0]):
                    updates = update_group([b.sac for b in branches], [b.batch() for b in branches],
                                           control_obs, rule=rule, learning=mode == "learning",
                                           learn_temperature=True, kl_caches=kl_caches)
                    for branch, row, update in zip(branches, records, updates):
                        branch.ticks += 1
                        row["updates"].append(dict(update, tick=branch.ticks, calibration_sha256=control_hash))
                for branch, spec, name, row in zip(branches, group, names, records):
                    row["branch"] = name
                    pair_end = len(branches) > 1 and any(b.raw >= horizon for b in branches)
                    if pair_end and branch.raw < horizon:
                        row["pair_end"] = True
                    if branch.raw in RETURN_MARKERS or row.get("pair_end"):
                        row["return_marker"] = dict(completed_episodes=len(branch.episodes),
                                                    mean_episode_return=float(np.mean(branch.episodes))
                                                    if branch.episodes else None,
                                                    partial_episode_return=branch.episode_return)
                    if pilot == "B" and branch.raw % FROZEN_GRADIENT_INTERVAL == 0:
                        row["gradients"] = gradient_diagnostics(
                            trainer._sac_agent.actor, trainer._sac_agent.temperature, saved,
                            diagnostic_observations, diagnostic_key, branch.sac._cfg.critic_use_cdq,
                            checkpoint_cache=gradient_cache,
                            own_critic=branch.sac.critic if mode == "learning" else None, own_size=spec[1])
                    rows.append(row)
                if warm_rows is not None:
                    warm_rows.append({k: copy.deepcopy(v) for k, v in records[0].items()
                                      if k not in ("branch", "gradients")})
                    lead = branches[0]
                    if counts[0] or lead.raw >= horizon:
                        warm_rows = None
                    elif len(lead.replay) == lead.replay._min_length - 1:
                        # The next transition reaches the replay minimum and the first update.
                        state = {k: v for k, v in lead.snapshot().items() if k != "models"}
                        if not cache_path.exists():
                            atomic_write_bytes(cache_path, pickle.dumps(
                                dict(key=key, state=state, rows=warm_rows), protocol=5))
                        warm_rows = None
                done = any(b.raw == horizon for b in branches)
                stopping = checkpoint_requested()
                if done or stopping or branches[0].interactions % save_every == 0:
                    if done and binding.get("protocol") in UNIFIED_PROTOCOLS:
                        # A completed assay never needs to resume an optimizer or replay.
                        # Preserve counters, returns and all committed raw metric segments.
                        states = [dict(raw=b.raw, ticks=b.ticks, interactions=b.interactions,
                                       episodes=b.episodes, episode_return=b.episode_return) for b in branches]
                    else:
                        states = [b.snapshot() for b in branches]
                    journal.save(dict(complete=done, branches=states), rows)
                    rows = []
                if stopping:
                    return False
            if wandb_entity is not None:
                publish_group(journal, wandb_entity)
    return True
