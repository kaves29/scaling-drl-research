"""Training loop of the application study: simulator -> replay -> updates -> next action, all on the device.

One process trains several seeds of one condition together. Entry point: run.py --experiment app_train.
"""

import contextlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

import wandb
from application import config, layouts
from application.agent import Learner, empty_replay, init_networks, stack, take
from application.bridge import to_jax, to_torch
from application.diagnostics import Diagnostics
from application.env import simulation
from application.episodes import EpisodeSplitter, episode_table, summarize
from application.features import Features, make_maps
from application.logging import DONE, RunLog, run_dir, run_name
from experiments.exp12.precision import configure_compilation_cache, set_matmul_precision
from experiments.exp12.probe import check_steps
from experiments.exp12.state import commit_state_dir, latest_state_dir, load_meta, new_state_dir, save_meta
from utils.run_metadata import RUN_METADATA_FILENAME, load_run_metadata

EVAL_STREAM = 0x4556414C  # "EVAL"
STAND = (-1.0, 0.0)  # the action of a rover that waits: no speed, no turn
PARKED = (0.0, 0.0, 0.0, 0.0, 0.0, 0.2)  # and its episode (state.EPISODE)
CARRIED = ("count", "base", "updates")


def prepare_jax():
    """Before JAX touches the GPU: leave memory to the simulator, then the core precision and compile cache."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    set_matmul_precision()
    configure_compilation_cache()


def save_tree(path, tree):
    np.savez(path, *[np.asarray(x) for x in jax.tree_util.tree_leaves(tree)])


class Disk:
    """Writes big files one after the other in the background, so training goes on meanwhile."""

    def __init__(self):
        self.pool, self.pending = ThreadPoolExecutor(1), []

    def submit(self, write, *args, **arrays):
        self.pending.append(self.pool.submit(write, *args, **arrays))

    def wait(self):
        """Also raises what went wrong. Called before new arrays are copied, so host memory holds one save at a time."""
        pending, self.pending = self.pending, []
        for job in pending:
            job.result()


def load_tree(path, template):
    """Arrays saved by save_tree in the structure of template; shapes and types must match."""
    leaves, structure = jax.tree_util.tree_flatten(jax.tree.map(jnp.asarray, template))  # the step count is an int
    with np.load(path, allow_pickle=False) as data:
        saved = [data[f"arr_{i}"] for i in range(len(data.files))]
    if [(x.shape, x.dtype) for x in saved] != [(x.shape, x.dtype) for x in leaves]:
        raise ValueError(f"{path} does not fit this network configuration")
    return jax.tree_util.tree_unflatten(structure, [jnp.asarray(x) for x in saved])


def load_replay(path, capacity, state_dim, seeds=None, first=None):
    """A saved replay (first `first` rows) at the start of an empty one. seeds: leading axis, if stacked."""
    empty = empty_replay(capacity, state_dim)
    with np.load(path, allow_pickle=False) as data:
        if seeds is None:
            return {k: v.at[:first].set(data[k][:first]) for k, v in empty.items()}
        return {
            k: jnp.zeros((seeds, *v.shape), v.dtype).at[:, : data[k].shape[1]].set(data[k]) for k, v in empty.items()
        }


def scene_size(cfg):
    """Rovers in the simulator: every seed has its training rovers and, if more are asked for, evaluation rovers."""
    return len(cfg.seeds) * max(int(cfg.num_train_envs), int(cfg.evaluation_rovers))


def eval_episodes(cfg, assets, split, n):
    """Fixed start conditions [n, 6]: the same for every run, spread evenly over the split's layouts."""
    ids = layouts.split_ids(assets["config"], split)
    ids = ids[np.arange(n) * len(ids) // n] if n <= len(ids) else ids[np.arange(n) % len(ids)]
    goals, starts = assets["starts"].shape[1:3]
    out = np.empty((n, 6), np.float32)
    for i, layout in enumerate(ids):
        rng = np.random.default_rng([EVAL_STREAM, assets["config"]["seed"], int(layout), i])
        out[i] = (
            layout,
            rng.integers(goals),
            rng.integers(starts),
            rng.integers(assets["rssi"].shape[1]),
            rng.uniform(-np.pi, np.pi),
            rng.uniform(*cfg.task.friction),
        )
    return out


def save_rows(path, rows):
    """Written under another name first: a process with another seed may be looking for it."""
    np.savez(path.with_suffix(".tmp.npz"), **rows)
    os.replace(path.with_suffix(".tmp.npz"), path)


def other_seed_rows(cfg, seed, assets, k):
    """(rows, seed) that the nearest earlier seed of the same condition saved at check k; (None, -1) if there is none.
    For a process with one seed; with several seeds the next one in the process is used."""
    first = seed - (seed - 1) % 10  # 1-10 official, 101-110, 111-120, ... development
    for step in range(1, 10):
        other = first + (seed - first - step) % 10
        path = run_dir(cfg, other)
        rows, stored = path / "checks" / f"rows_{k:02d}.npz", load_run_metadata(path / RUN_METADATA_FILENAME)
        if rows.exists() and stored:
            same = (
                stored["protocol_hash"]
                == load_run_metadata(run_dir(cfg, seed) / RUN_METADATA_FILENAME)["protocol_hash"]
            )
            if same and stored["launches"][0]["asset_sha256"] == assets["sha256"]:
                with np.load(rows) as data:
                    return dict(data), other
    return None, -1


def goal_rssi(assets):
    """True RSSI at every goal; [layout, goal, base]."""
    cells = np.floor(assets["goals"] / assets["config"]["cell"] + 1e-4).astype(int)
    rows = np.arange(len(cells))[:, None, None]
    return assets["rssi"][
        rows, np.arange(assets["rssi"].shape[1])[None, None], cells[:, :, None, 1], cells[:, :, None, 0]
    ]


class AppTrainer:
    def __init__(self, cfg, env, assets):
        self.cfg, self.env, self.assets = cfg, env, assets
        self.seeds, self.rovers = len(cfg.seeds), int(cfg.num_train_envs)
        # Per seed, the first `rovers` of `drivers` train; the others only drive in evaluations and wait in between.
        self.drivers = env.num // self.seeds
        self.total = int(cfg.num_env_steps)
        self.features = Features(cfg, assets["config"]["cell"])
        maps = make_maps(assets, float(cfg.task.outage_dbm))
        ranges = (assets["config"]["train"], *assets["starts"].shape[1:3], assets["rssi"].shape[1])
        self.learner = Learner(cfg, self.features, maps, ranges)
        self.diagnostics = Diagnostics(cfg, self.features, self.learner)
        self.goal_rssi = goal_rssi(assets)
        self.count = self.base = self.updates = 0  # transitions of this run, inherited transitions, updates; per seed
        self.capacity = int(cfg.buffer.max_length)
        self.splitter = EpisodeSplitter(self.seeds * self.rovers)
        self.records, self.infos, self.disk = [], [], Disk()
        self.s = self.fresh = self.logs = None
        self._schedule()

    def _schedule(self):
        c, probe = self.cfg, self.cfg.probe
        self.checks = {step: k for k, step in enumerate(check_steps(self.total, int(probe.checks)), 1)}
        self.snapshots = {round(f * self.total) for f in c.checkpoint.snapshots}
        window, evaluate = int(c.logging_per_interaction_step), int(c.evaluation_per_interaction_step)
        every = {
            "logging": window,
            "evaluation": evaluate,
            "check": min(self.checks),
            "checkpoint": int(c.checkpoint.every),
            **{f"snapshot {x}": x for x in self.snapshots},
        }
        for name, step in every.items():
            if step % self.rovers or step % window:
                raise ValueError(
                    f"{name} interval {step} must be a multiple of {self.rovers} rovers and of the "
                    f"logging window {window}"
                )
        if min(self.checks) % evaluate or min(self.checks) <= int(c.buffer.min_length):
            raise ValueError("checks must coincide with evaluations and come after the first update")

    # ------------------------------------------------------------ simulator <-> learner

    def _training(self, x):
        """The training rovers of a simulator array; [K * drivers, ...] -> [K, rovers, ...]."""
        return x.reshape(self.seeds, self.drivers, *x.shape[1:])[:, : self.rovers]

    def _jax(self, x, everyone=False):
        return to_jax(x.reshape(self.seeds, self.drivers, *x.shape[1:]) if everyone else self._training(x))

    def _torch(self, x, idle=0.0):
        """A learner array for every rover of the simulator; `idle` is the value for rovers that wait."""
        import torch

        x = to_torch(x)
        if x.shape[1] < self.drivers:
            rest = torch.as_tensor(idle, dtype=x.dtype, device=x.device)
            x = torch.cat([x, rest.expand(self.seeds, self.drivers - x.shape[1], *x.shape[2:])], 1)
        return x.reshape(self.env.num, *x.shape[2:])

    def _transition(self, state, action, step):
        after, _, reward, terminated, truncated = step
        return {
            "state": state,
            "next": self._jax(after),
            "action": action,
            "reward": self._jax(reward),
            "terminated": self._jax(terminated.float()),
            "truncated": self._jax(truncated.float()),
        }

    def _set_next(self, action, episodes, noise):
        self.action = action
        self.inputs = [self._torch(action, STAND), self._torch(episodes, PARKED), self._torch(noise)]

    # ------------------------------------------------------------ start, save, restore

    def initialise(self):
        self.s = self.learner.init(self.capacity)
        self.fresh = self._fresh_critics()

    def _fresh_critics(self):
        """The untrained critics (reference of the plasticity probe); the initialiser is deterministic."""
        return stack([init_networks(self.cfg, self.features, int(x))[2] for x in self.cfg.seeds]).params

    def start(self):
        """First episodes and first action; then the evaluation at step 0."""
        episodes, noise = self.learner.start(self.s, jnp.arange(self.seeds))
        self.state = self._jax(self.env.reset(self._torch(episodes, PARKED), self._torch(noise)))
        if self.base:
            self.s, *nxt = self.learner.next_action(self.s, self.state, self.base)
        else:
            blank = jax.tree.map(lambda x: x[:, : self.rovers], self.s.replay)
            self.s, *nxt = self.learner.collect(self.s, blank, self.state, 0, True)
        self._set_next(*nxt)

    def save_state(self, root):
        self.disk.wait()
        path = new_state_dir(root, self.count)
        n = min(self.base + self.count, self.capacity)
        self.disk.submit(save_tree, path / "learner.npz", jax.device_get(self.s.replace(replay={})))
        replay = {k: np.asarray(v[:, :n]) for k, v in self.s.replay.items()}
        self.disk.submit(np.savez, path / "replay.npz", **replay)
        np.savez(
            path / "simulator.npz",
            **{k: v.cpu().numpy() for k, v in self.env.snapshot().items()},
            **{f"input_{i}": x.cpu().numpy() for i, x in enumerate(self.inputs)},
        )
        save_meta(
            path,
            {
                **{k: getattr(self, k) for k in CARRIED},
                "open_episodes": self.splitter.open,
                "wandb_ids": [log.wandb_id for log in self.logs],
            },
        )
        self.disk.submit(commit_state_dir, root, path)

    def restore_state(self, path):
        """Continues a saved run. The learner continues exactly; GPU physics may differ in the last digits."""
        for k, v in load_meta(path).items():
            if k in CARRIED:
                setattr(self, k, v)
        self.splitter.open = load_meta(path)["open_episodes"]
        self.capacity = max(self.capacity, self.base + self.total)
        template = self.learner.init(1).replace(replay={})
        self.s = load_tree(path / "learner.npz", template).replace(
            replay=load_replay(path / "replay.npz", self.capacity, self.features.state_dim, self.seeds)
        )
        self.fresh = self._fresh_critics()
        with np.load(path / "simulator.npz") as data:
            saved = {k: data[k] for k in data.files}
        import torch

        self.inputs = [torch.as_tensor(saved.pop(f"input_{i}"), device=self.env.device) for i in range(3)]
        self.env.restore(saved)
        self.state, self.action = self._jax(self.env.state), self._jax(self.inputs[0])

    def snapshot(self):
        """Per seed: weights, optimiser states and normaliser now; the replay (which contains every earlier
        one, because nothing is overwritten) with the last snapshot."""
        self.disk.wait()
        n, networks = self.base + self.count, jax.device_get(self.s.replace(replay={}))
        for i, log in enumerate(self.logs):
            self.disk.submit(save_tree, log.dir / "snapshots" / f"step_{self.count:09d}.npz", take(networks, i))
            if self.count == max(self.snapshots) and self.cfg.checkpoint.snapshot_replay:
                replay = {k: np.asarray(v[i, :n]) for k, v in self.s.replay.items()}
                self.disk.submit(np.savez, log.dir / "snapshots" / "replay.npz", **replay)

    # ------------------------------------------------------------ training

    def advance(self):
        """One control step of every rover and, once the replay is warm, 2 updates per new transition."""
        step = self.env.step(*self.inputs)
        self.records.append(self._training(step[1]).flatten(0, 1))
        transition, state = self._transition(self.state, self.action, step), self._jax(self.env.state)
        before = self.base + self.count
        stored = before + self.rovers
        if stored < int(self.cfg.buffer.min_length):
            self.s, *nxt = self.learner.collect(self.s, transition, state, stored, False)
        else:
            if self.updates == 0:
                self.s = self.s.replace(churn_reference=self.learner.churn_reference(self.s, before, before))
            if not self.infos:
                self.s = self.s.replace(kl_reference=self.learner.kl_reference(self.s, before, before))
            self.s, *nxt, info = self.learner.step(
                self.s, transition, state, stored, self.updates, min(stored, self.capacity)
            )
            self.infos.append(info)
            self.updates += self.learner.updates
        self.state = state
        self._set_next(*nxt)
        self.count += self.rovers

    def train(self, state_root):
        while self.count < self.total:
            self.advance()
            step = self.count
            if step % int(self.cfg.logging_per_interaction_step):
                continue
            self.log_window()
            media = None
            if step % int(self.cfg.evaluation_per_interaction_step) == 0:
                self.evaluate("heldout", "eval")
            if step in self.checks:
                media = self.check(self.checks[step])
            for i, log in enumerate(self.logs):
                log.flush(step, media and media[i])
            if step in self.snapshots:
                self.snapshot()
            if step % int(self.cfg.checkpoint.every) == 0 and step < self.total:
                self.save_state(state_root)

    def log_window(self):
        """One host transfer per window: every update's metrics, every rover's step records."""
        size = min(self.base + self.count, self.capacity)
        if self.infos:
            host = jax.device_get(self.infos)
            series = {k: np.concatenate([x[k] for x in host], 1) for k in host[0]}
            networks = jax.device_get(self.diagnostics.network_metrics(self.s, self.count, size))
            for i, log in enumerate(self.logs):
                # Core convention: window means; the cosine only over the updates where it was computed.
                log.add({k: np.nanmean(v[i]) for k, v in series.items()})
                log.add(
                    {
                        "train/actor_loss_var": np.var(series["train/actor_loss"][i]),
                        "train/actor_gnorm_std": np.std(series["train/actor_gnorm"][i]),
                        "train/churn": np.mean(series["train/policy_churn"][i]),
                        "train/updates": self.updates,
                    }
                )
                log.add({k: v[i] for k, v in networks.items()})
        import torch

        block = torch.stack(self.records).cpu().numpy()
        self.records, self.infos = [], []
        rows, starts, rovers = self.splitter.add(block)
        table = episode_table(rows, starts, self.cfg.task, self.goal_rssi)
        for i, log in enumerate(self.logs):
            mine = rovers // self.rovers == i
            log.add(summarize({k: v[mine] for k, v in table.items()} if mine.any() else {}, self.cfg.task, "rollout"))

    # ------------------------------------------------------------ rollouts outside training

    def rollout(self, queue, temperature, noise_seed, steps=None, scramble=False, keep=False):
        """Lets every rover drive its queue of episodes, then puts all training episodes back.

        queue: [K * drivers, Q, 6]. Runs `steps` control steps, or until every queue is finished.
        Returns (records [T, K * drivers, columns] on the host, transitions [K, T, rovers, ...] if keep)."""
        import torch

        saved, queue = self.env.snapshot(), torch.as_tensor(np.asarray(queue), device=self.env.device)
        rover, turn = torch.arange(self.env.num, device=self.env.device), torch.zeros(
            self.env.num, dtype=torch.long, device=self.env.device
        )
        noise_key, size = jax.random.PRNGKey(noise_seed), min(self.base + self.count, self.capacity)
        first = jnp.tile(jax.random.normal(jax.random.fold_in(noise_key, 2**31 - 1), (self.drivers,)), (self.seeds, 1))
        state = self._jax(self.env.reset(queue[:, 0], self._torch(first)), everyone=True)
        records, transitions = [], []
        for t in range(steps or queue.shape[1] * int(self.cfg.task.max_steps)):
            args = (self.s, state, self.count, t, float(temperature), noise_key)
            action, noise = self.learner.act_scrambled(*args, size) if scramble else self.learner.act(*args)
            step = self.env.step(self._torch(action), queue[rover, (turn + 1) % queue.shape[1]], self._torch(noise))
            records.append(step[1])
            if keep:
                mine = lambda x: x[:, : self.rovers]
                transitions.append(self._transition(mine(state), mine(action), step))
            turn = turn + (step[3] | step[4])
            state = self._jax(self.env.state, everyone=True)
            if steps is None and t % 50 == 49 and bool((turn >= queue.shape[1]).all()):
                break
        records = torch.stack(records).cpu().numpy()
        self.env.restore(saved)
        return records, jax.tree.map(lambda *x: jnp.stack(x, 1), *transitions) if keep else None

    def evaluate(self, split, prefix, scramble=False):
        """Deterministic policy on fixed episodes. Returns each seed's per-episode table."""
        n = int(self.cfg.num_eval_episodes if split == "heldout" else self.cfg.checks.train_layout_episodes)
        episodes = eval_episodes(self.cfg, self.assets, split, n)
        cars = self.drivers
        turns = -(-n // cars)
        ids = np.arange(cars)[:, None] + cars * np.arange(turns)  # rover r drives episodes r, r + cars, ...
        queue = np.tile(episodes[ids % n], (self.seeds, 1, 1))
        records, _ = self.rollout(queue, 0.0, EVAL_STREAM, scramble=scramble)
        tables = []
        for i, log in enumerate(self.logs):
            rows, starts, rovers = EpisodeSplitter(cars).add(records[:, i * cars : (i + 1) * cars])
            table = episode_table(rows, starts, self.cfg.task, self.goal_rssi)
            order = np.arange(len(starts)) - np.searchsorted(rovers, rovers)  # how many this rover drove before
            episode = rovers + cars * order
            chosen = (order < turns) & (episode < n)
            table = {k: v[chosen] for k, v in {**table, "episode": episode}.items()}
            if len(table["episode"]) != n:
                raise RuntimeError(f"{len(table['episode'])} of {n} evaluation episodes finished")
            log.add(summarize(table, self.cfg.task, prefix))
            keep = np.repeat(chosen, np.diff(np.append(starts, len(rows))))
            log.save(f"eval/{prefix}_{self.count:09d}", rows=rows[keep], **table)
            tables.append(table)
        return tables

    # ------------------------------------------------------------ checks

    def check(self, k):
        """The expensive measurements, at 5 points of a run. k = 0: Pilot 3, after fitting the fresh critic."""
        size, d = min(self.base + self.count, self.capacity), self.diagnostics
        train = self.evaluate("train", "eval_train")
        if self.count in self.snapshots:
            self.evaluate("heldout", "eval_scrambled", scramble=True)
        steps = int(self.cfg.checks.heldout_steps)
        draws = jax.vmap(lambda key: self.learner.draw(jax.random.fold_in(key, 1000 + k), (self.drivers, 32)))(
            self.s.data_key
        )
        _, heldout = self.rollout(draws.reshape(self.env.num, 32, 6), 1.0, EVAL_STREAM + 1 + k, steps=steps, keep=True)
        rows, seeds = d.validation_rows(self.s, self.count, size), [int(x) for x in self.cfg.seeds]
        for i, log in enumerate(self.logs):
            save_rows(log.dir / "checks" / f"rows_{k:02d}.npz", {name: v[i] for name, v in rows.items()})
        if self.seeds > 1:
            others, peers = jax.tree.map(lambda x: np.roll(x, -1, 0), rows), seeds[1:] + seeds[:1]
        else:
            others, peer = other_seed_rows(self.cfg, seeds[0], self.assets, k)
            others, peers = others and jax.tree.map(lambda x: x[None], others), [peer]
        metrics, arrays = d.heldout(self.s, heldout, others, self.count, size)
        shared = jax.device_get(
            {
                **{f"probe_r2/{name}": v for name, v in d._probes(self.s, self.count, size).items()},
                **d._teach(self.s, self.count, size),
                **d._shares(self.s, size),
            }
        )
        visits = np.asarray(d.visits(self.s, size))
        probe, raw = [{}] * self.seeds, [{}] * self.seeds
        if k and self.cfg.probe.enabled:
            probe, raw = d.plasticity(self.s, self.fresh, k, size)
        heldout, media = jax.device_get(heldout), []
        for i, log in enumerate(self.logs):
            log.add({name: v[i] for name, v in shared.items()})
            log.add({**metrics[i], **probe[i], "supplementary/validation_seed": peers[i]})
            for name in ("return", "success"):
                log.add({f"generalisation/{name}_gap": train[i][name].mean() - log.row[f"eval/avg_{name}"]})
            log.save(
                f"checks/check_{k:02d}",
                visits=visits[i],
                **{f"heldout_{n}": v[i] for n, v in heldout.items()},
                **{n: v[i] for n, v in arrays.items()},
                **{f"probe_{n}": v for n, v in raw[i].items()},
            )
            image = visits[i].sum(0)[::-1].astype(np.float64)
            media.append({"data/visits": wandb.Image((255 * image / max(image.max(), 1)).astype(np.uint8))})
        return media


@contextlib.contextmanager
def session(cfg):
    """Yields (trainer, state root), restored if a saved state exists; None if every run is complete."""
    prepare_jax()
    done = [(run_dir(cfg, x) / DONE).exists() for x in cfg.seeds]
    if all(done):
        print(f"[app] {run_name(cfg, cfg.seeds[0])} and its group are complete; nothing to do", flush=True)
        yield None
        return
    if any(done):
        raise ValueError(
            f"only some of the seeds {list(cfg.seeds)} are complete; run the rest with their own seeds list"
        )
    assets = layouts.load_assets(config.assets_dir(cfg))
    if assets["config"] != config.as_dict(cfg.layouts):
        raise ValueError(f"{config.assets_dir(cfg)} was built with other layout settings than this config")
    first = run_dir(cfg, cfg.seeds[0])
    state_root = first.parent / "_groups" / f"{first.name}_x{'-'.join(str(x) for x in cfg.seeds)}"
    device = "cuda:0" if jax.default_backend() == "gpu" else "cpu"
    with simulation(cfg, assets, scene_size(cfg), device) as env:
        trainer = AppTrainer(cfg, env, assets)
        latest = latest_state_dir(state_root)
        if latest is not None:
            trainer.restore_state(latest)
            print(f"[app] resumed at {trainer.count} transitions from {latest}", flush=True)
        ids = load_meta(latest)["wandb_ids"] if latest is not None else [None] * trainer.seeds
        trainer.logs = [
            RunLog(cfg, x, assets, i, trainer.count if latest is not None else None) for x, i in zip(cfg.seeds, ids)
        ]
        yield trainer, state_root


def finish(trainer, state_root):
    import shutil

    trainer.disk.wait()  # DONE is written last
    for log in trainer.logs:
        log.finish(trainer.count)
    shutil.rmtree(state_root, ignore_errors=True)  # the last snapshot and the replay are in the run directories


def run(args):
    cfg = config.compose(args["config_name"], args["overrides"], args["config_path"])
    if cfg.swap is not None:
        raise ValueError("this config is a Pilot 3 branch; use --experiment app_swap")
    began = time.time()
    with session(cfg) as opened:
        if opened is None:
            return
        trainer, state_root = opened
        if trainer.s is None:
            trainer.initialise()
            trainer.start()
            trainer.evaluate("heldout", "eval")
            for log in trainer.logs:
                log.flush(0)
        trainer.train(state_root)
        finish(trainer, state_root)
    print(f"[app] finished {trainer.seeds} runs in {(time.time() - began) / 60:.1f} min", flush=True)
