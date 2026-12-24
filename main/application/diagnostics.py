"""Measurements of a training state. Nothing here changes it.

network_metrics     the core study's dormant ratios, feature / weight norms and stable ranks
td / monte_carlo    held-out TD error, train-validation gaps, value error (formulas of the official Exp 2,
                    branch exp2-official, main/experiments/exp12/{heldout_td,heldout_returns,official_exp2}.py)
linear_probes       R^2 of a linear read-out of hidden world values from every layer
teaching            what the critic's inputs do to its values, and the RSSI history to the actor
replay_shares       what the replay contains
plasticity          the core plasticity probe, for all seeds at once
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from application.agent import actor_gradient
from experiments.exp12 import probe as core_probe
from experiments.exp12 import twin
from experiments.exp12.trigger import bootstrap_interval, trigger_config, triggered
from scale_rl.networks.metrics import get_dormant_ratio, get_feature_norm, get_weight_norm
from scale_rl.networks.metrics import flatten_dict

METRICS, TD, PROBE, TEACHING = 11, 12, 13, 14  # streams of the per-seed data key
CRITIC = "intermediates_VmapSACCritic_0_encoder"
ACTOR = "intermediates_encoder"


def stable_rank(features, threshold=0.01):
    """Core get_srank without its Python loop: singular values needed for 99% of their sum."""
    sv = jnp.linalg.svd(features, full_matrices=False, compute_uv=False)
    return 1 + jnp.sum(jnp.cumsum(sv)[:-1] < jnp.sum(sv) * (1 - threshold))


def activations(trainer, *inputs, **kw):
    """Every layer's output, core naming: {'intermediates_encoder_Dense_0___call__': (array,), ...}."""
    return flatten_dict(trainer.apply({"params": trainer.params}, *inputs, capture_intermediates=True, **kw)[1])


def layer_metrics(layers, final, prefix, names):
    features = jnp.asarray(layers[final])
    return {
        f"{prefix}_DR0.1": get_dormant_ratio(layers, names, 0.1)[f"{names}/dormant_total"],
        f"{prefix}_DR0.2": get_dormant_ratio(layers, names, 0.2)[f"{names}/dormant_total"],
        f"{prefix}_fnorm": get_feature_norm(features),
        f"{prefix}_srank": stable_rank(features.reshape(-1, features.shape[-1])),
    }


def min_q(critic, obs, action):
    return jnp.min(critic(observations=obs, actions=action), 0).reshape(-1)


TEACHING_CHUNK = 1_024  # rows per critic pass: the whole pool at once needs over 9 GB for the largest critic


def in_chunks(f, *arrays):
    """f over the rows of the arrays, TEACHING_CHUNK rows at a time, one after the other. f must treat rows alone."""
    n, size = arrays[0].shape[0], TEACHING_CHUNK
    full = n - n % size
    out = []
    if full:
        blocks = tuple(x[:full].reshape(-1, size, *x.shape[1:]) for x in arrays)
        y = jax.lax.map(lambda block: f(*block), blocks)
        out.append(y.reshape(full, *y.shape[2:]))
    if n > full:
        out.append(f(*(x[full:] for x in arrays)))
    return jnp.concatenate(out)


def mc_returns(reward, terminated, truncated, bootstrap, gamma):
    """Discounted return to the end of each episode, one rover per column; a truncated episode or the end of
    the rollout adds gamma * bootstrap. Also whether each step's episode ended with a real termination."""
    out, complete = np.empty_like(bootstrap, np.float64), np.zeros(reward.shape, bool)
    running, done = np.zeros(reward.shape[1]), np.zeros(reward.shape[1], bool)
    for t in range(len(reward) - 1, -1, -1):
        cut = truncated[t].astype(bool) | (t == len(reward) - 1)
        end = terminated[t].astype(bool)
        running = np.where(end, 0.0, np.where(cut, bootstrap[t], running))
        done = np.where(end, True, np.where(cut, False, done))
        running = reward[t] + gamma * running
        out[t], complete[t] = running, done
    return out, complete


def discounted(reward, done, gamma):
    """Reward-only return to go, reset where an episode ends."""
    out, running = np.empty(reward.shape, np.float64), np.zeros(reward.shape[1])
    for t in range(len(reward) - 1, -1, -1):
        running = reward[t] + gamma * np.where(done[t], 0.0, running)
        out[t] = running
    return out


class Diagnostics:
    def __init__(self, cfg, features, learner):
        self.cfg, self.features, self.learner = cfg, features, learner
        self.critic_view = features.inputs(cfg.info)[1]
        self.gamma, self.batch = float(cfg.gamma), int(cfg.checks.td_batch)
        mapped = learner.over_seeds
        self.network_metrics = mapped(self._network_metrics, (0, None, None))
        self._td = mapped(self._td_parts, (0, 0, 0, None, None))
        self._values = mapped(self._h_values, (0, 0, None))
        self._probes = mapped(self._linear_probes, (0, None, None))
        self._teach = mapped(self._teaching, (0, None, None))
        self._shares = mapped(self._replay_shares, (0, None))
        self.visits = mapped(self._visits, (0, None))
        self.probe_cfg = core_probe.probe_config(cfg)
        self.probe_tx = core_probe.critic_optimizer(cfg.agent)
        self._pool = mapped(self._probe_pool, (0, 0))

    def key(self, s, stream, count):
        return jax.random.fold_in(jax.random.fold_in(s.data_key, stream), count)

    # ------------------------------------------------------------ core metrics

    def _network_metrics(self, s, count, size):
        batch = self.learner.batches(s, self.key(s, METRICS, count), (self.learner.batch,), size)
        out = layer_metrics(activations(s.actor, batch["observation"]), f"{ACTOR}___call__", "train/actor", "actor")
        out["train/actor_wnorm"] = get_weight_norm(s.actor.params, "actor")["actor/weightnorm_total"]
        layers = activations(s.critic, batch["observation"], batch["action"])
        for q in range(2):
            one = {k: jnp.asarray(v)[:, q] for k, v in layers.items()}
            out.update(layer_metrics(one, f"{CRITIC}___call__", f"train/critic_q{q + 1}", "critic"))
        out["train/critic_wnorm"] = get_weight_norm(s.critic.params, "critic")["critic/weightnorm_total"]
        return out

    # ------------------------------------------------------------ held-out TD error and value error

    def _residual(self, s, batch, key):
        dist = s.actor(observations=batch["next_observation"])
        action = dist.sample(seed=key)
        soft = min_q(s.target_critic, batch["next_observation"], action) - s.temperature() * dist.log_prob(action)
        target = batch["reward"] + self.gamma * (1 - batch["terminated"]) * soft
        return min_q(s.critic, batch["observation"], batch["action"]) - target

    def _td_parts(self, s, other_rows, heldout, count, size):
        """Mean squared TD error on equal batches of D (own replay), V (another seed's), H (fresh policy data)."""
        k_d, k_h, k_a = jax.random.split(self.key(s, TD, count), 3)
        pick = lambda rows, key, n: jax.tree.map(lambda x: x[jax.random.randint(key, (self.batch,), 0, n)], rows)
        n_h = heldout["reward"].shape[0]
        d = self.learner.batches(s, k_d, (self.batch,), size)
        h = self.learner.as_batch(s, pick(heldout, k_h, n_h))
        v = self.learner.as_batch(s, other_rows)
        gradient, delta = actor_gradient(s, h)
        return {
            **{name: jnp.mean(self._residual(s, b, k_a) ** 2) for name, b in (("D", d), ("V", v), ("H", h))},
            "gradient_norm": gradient,
            "delta_norm": delta,
        }

    def _h_values(self, s, heldout, count):
        batch = self.learner.as_batch(s, heldout)
        dist = s.actor(observations=batch["next_observation"])
        action = dist.sample(seed=self.key(s, TD, count + 1))
        bootstrap = min_q(s.target_critic, batch["next_observation"], action) - s.temperature() * dist.log_prob(action)
        return min_q(s.critic, batch["observation"], batch["action"]), bootstrap

    def validation_rows(self, s, count, size):
        """The rows of each seed's replay that serve as V for another seed; [K, td_batch, ...]."""
        index = jax.random.randint(jax.random.fold_in(jax.random.PRNGKey(TD), count), (self.batch,), 0, size)
        return jax.device_get(jax.tree.map(lambda x: x[:, index], s.replay))

    def heldout(self, s, heldout, others, count, size):
        """heldout: transitions [K, T, R, ...] of the current policy on training layouts, never stored in a replay.
        others: validation_rows of another seed for each seed, or None. Returns (metrics per seed, raw arrays)."""
        seeds, steps, rovers = heldout["reward"].shape
        flat = jax.tree.map(lambda x: x.reshape(seeds, steps * rovers, *x.shape[3:]), heldout)
        rows = others or jax.tree.map(lambda x: x[:, : self.batch], s.replay)  # placeholder: V is NaN then
        td = jax.device_get(self._td(s, rows, flat, count, size))
        q, bootstrap = (np.asarray(x).reshape(seeds, steps, rovers) for x in self._values(s, flat, count))
        host = {k: np.asarray(heldout[k]) for k in ("reward", "terminated", "truncated")}
        metrics, arrays = [], {"q": q, "bootstrap": bootstrap, "mc_return": np.empty_like(q)}
        for i in range(seeds):
            r, end, cut = (host[k][i] for k in ("reward", "terminated", "truncated"))
            g, complete = mc_returns(r, end, cut, bootstrap[i], self.gamma)
            arrays["mc_return"][i] = g
            error = q[i] - g
            only_reward = discounted(r, (end + cut) > 0, self.gamma)
            v = float(td["V"][i]) if others else float("nan")
            d, h = float(td["D"][i]), float(td["H"][i])
            constant = np.var(g) == 0
            metrics.append(
                {
                    "heldout/train_td_mse": d,
                    "heldout/test_td_mse": h,
                    "heldout/gradient_norm": float(td["gradient_norm"][i]),
                    "heldout/delta_norm": float(td["delta_norm"][i]),
                    "heldout/reward_return_mse_complete": (
                        float(np.mean((q[i] - only_reward)[complete] ** 2)) if complete.any() else float("nan")
                    ),
                    "supplementary/td_D": d,
                    "supplementary/td_V": v,
                    "supplementary/td_H": h,
                    "supplementary/gap1": v / d,
                    "supplementary/gap2": h / v,
                    "supplementary/gap_total": h / d,
                    "supplementary/mc/mse": float(np.mean(error**2)),
                    "supplementary/mc/nmse": float("nan") if constant else float(np.mean(error**2) / np.var(g)),
                    "teaching/q_minus_mc_return": float(error.mean()),
                    "teaching/q_mc_correlation": (
                        float("nan")
                        if constant or q[i].std() == 0
                        else float(np.corrcoef(q[i].ravel(), g.ravel())[0, 1])
                    ),
                }
            )
        return metrics, arrays

    # ------------------------------------------------------------ knowledge probes

    def _linear_probes(self, s, count, size):
        """The knowledge probes on states of the run's own replay."""
        index = jax.random.randint(self.key(s, PROBE, count), (int(self.cfg.checks.probe_pool),), 0, size)
        return self.read_out(s, s.replay["state"][index], s.replay["action"][index])

    def read_out(self, s, state, action):
        """R^2 on layouts the read-out was not fitted on; {network/layer/value: R^2}."""
        c = self.cfg.checks
        obs, truth = self.learner.normalized(s, state), self.features.truths(state, self.learner.maps)
        test = state[:, self.features.slices["layout"]][:, 0].astype(jnp.int32) % int(c.probe_test_every) == 0
        layers = {}
        for net, prefix, acts, pick in (
            ("actor", ACTOR, activations(s.actor, obs), lambda x: x[0]),
            ("critic", CRITIC, activations(s.critic, obs, action), lambda x: x[0, 0]),
        ):
            for name, value in acts.items():
                layer = name.removeprefix(prefix + "_").removesuffix("___call__")
                if name.startswith(prefix) and "_" in layer and layer.count("_") == 1 and layer[0].isupper():
                    layers[f"{net}/{layer}"] = pick(jnp.asarray(value))
        layers["actor/input"] = obs[:, slice(*self.features.inputs(self.cfg.info)[0])]
        layers["critic/input"] = obs[:, slice(*self.critic_view)]
        with jax.default_matmul_precision("highest"):
            return {
                f"{layer}/{name}": r2
                for layer, x in layers.items()
                for name, r2 in zip(self.features.TRUTHS, ridge_r2(x, truth, test, float(c.probe_ridge)))
            }

    # ------------------------------------------------------------ what the inputs do

    def _teaching(self, s, count, size):
        k_batch, k_action, k_perm = jax.random.split(self.key(s, TEACHING, count), 3)
        batch = self.learner.batches(s, k_batch, (int(self.cfg.checks.probe_pool),), size)
        obs, n = batch["observation"], batch["observation"].shape[0]
        swap = jax.random.permutation(k_perm, n)
        scramble = lambda a, b: obs.at[:, a:b].set(obs[swap, a:b])  # another replay state's values
        values = functools.partial(in_chunks, lambda o, a: min_q(s.critic, o, a))
        q = values(obs, batch["action"])
        out = {"teaching/q_std": q.std()}
        for name, (a, b) in self.features.channels.items():
            if self.critic_view[0] <= a and b <= self.critic_view[1]:
                change = jnp.abs(values(scramble(a, b), batch["action"]) - q).mean()
                out[f"teaching/q_change/{name}"] = change / (q.std() + 1e-8)
        first, last = self.features.channels["rssi"][0], self.features.channels["rssi_mask"][1]
        mean = lambda o: jnp.tanh(s.actor(observations=o).distribution.mean())
        if self.cfg.info != "oracle":
            out["teaching/action_change/rssi_history"] = jnp.linalg.norm(
                mean(scramble(first, last)) - mean(obs), axis=-1
            ).mean()
        action = s.actor(observations=obs).sample(seed=k_action)
        slope = in_chunks(lambda o, a: jax.grad(lambda x: min_q(s.critic, o, x).sum())(a), obs, action)
        out["teaching/dq_da_norm"] = jnp.linalg.norm(slope, axis=-1).mean()
        return out

    # ------------------------------------------------------------ replay contents

    def _replay_shares(self, s, size):
        rows = s.replay
        valid = jnp.arange(rows["reward"].shape[0]) < size
        truth = self.features.truths(rows["next"], self.learner.maps)
        share = lambda x: jnp.sum(x & valid) / size
        t = self.cfg.task
        distance = truth[:, self.features.TRUTHS.index("dead_zone_distance")]
        ended = rows["terminated"] > 0
        return {
            "data/share_outage": share(truth[:, 0] < t.outage_dbm),
            "data/share_near_dead_zone": share((distance > 0) & (distance <= t.near_dead_zone)),
            "data/share_collision": share(ended & (rows["reward"] < 0)),
            "data/share_success": share(ended & (rows["reward"] > 0)),
            "data/share_timeout": share(rows["truncated"] > 0),
        }

    def _visits(self, s, size, bins=50):
        """Replay states per layout and map cell; [layout, bins, bins], row = y."""
        layouts, grid = self.learner.maps.occupied.shape[0], self.learner.maps.occupied.shape[-1]
        state = s.replay["state"]
        xy = state[:, self.features.slices["pose"]][:, :2]
        cell = jnp.clip((xy / (self.features.cell * grid) * bins).astype(jnp.int32), 0, bins - 1)
        layout = state[:, self.features.slices["layout"]][:, 0].astype(jnp.int32)
        count = (jnp.arange(state.shape[0]) < size).astype(jnp.int32)
        return jnp.zeros((layouts, bins, bins), jnp.int32).at[layout, cell[:, 1], cell[:, 0]].add(count)

    # ------------------------------------------------------------ plasticity

    def _probe_pool(self, s, index):
        a, b = self.critic_view
        return self.learner.normalized(s, s.replay["state"][index])[:, a:b], s.replay["action"][index]

    def plasticity(self, s, fresh_params, check, size):
        """The core probe (Lyle et al. 2023), each seed with its own pool, targets and minibatches."""
        cfg, seeds = self.probe_cfg, [int(x) for x in self.cfg.seeds]
        single = twin.network_def(s.critic.network_def)
        rounds = []

        def one(current, fresh, obs, act, key):
            critics, _ = twin.expand({"current": (single_twin, current), "fresh": (single_twin, fresh)}, None)
            return core_probe.probe_round(single, critics, self.probe_tx, obs, act, key, cfg)

        single_twin = s.critic.network_def
        for r in range(cfg.rounds):
            index = np.stack([core_probe.probe_rng(x, check, r).integers(0, size, size=cfg.pool_size) for x in seeds])
            obs, act = self._pool(s, jnp.asarray(index))
            keys = jnp.stack([core_probe.probe_key(x, check, r) for x in seeds])
            rounds.append(jax.vmap(one)(s.critic.params, fresh_params, obs, act, keys))
        rounds = jax.device_get(rounds)
        t, metrics, raw = trigger_config(self.cfg), [], []
        for i, seed in enumerate(seeds):
            result = {
                name: {k: np.stack([rd[name][k][i] for rd in rounds]) for k in rounds[0][name]} for name in rounds[0]
            }
            result = twin.combine(result, ["current", "fresh"])
            out = core_probe.summarize(result)
            low, high = bootstrap_interval(out["loss_rounds"], seed, check, t.resamples, t.confidence)
            metrics.append(
                {
                    "probe/check_index": check,
                    "probe/score_current_iqm": out["score_current_iqm"],
                    "probe/score_fresh_iqm": out["score_fresh_iqm"],
                    "probe/loss_iqm": out["loss_iqm"],
                    "probe/ci_low": low,
                    "probe/ci_high": high,
                    "probe/triggered": float(triggered(low, t.null_threshold) and out["valid"]),
                }
            )
            raw.append({f"{n}_{k}": v for n, fields in result.items() for k, v in fields.items()})
        return metrics, raw


@functools.partial(jax.jit, static_argnames="ridge")
def ridge_r2(x, y, test, ridge):
    """R^2 per column of y on the rows where test is True, fitted on the others (closed-form ridge)."""
    fit = (~test).astype(x.dtype)[:, None]
    held = test.astype(x.dtype)[:, None]
    n = fit.sum()
    mean, y_mean = (fit * x).sum(0) / n, (fit * y).sum(0) / n
    std = jnp.sqrt((fit * (x - mean) ** 2).sum(0) / n)
    x = jnp.where(std > 1e-6, (x - mean) / jnp.maximum(std, 1e-6), 0.0)
    y_std = jnp.sqrt((fit * (y - y_mean) ** 2).sum(0) / n) + 1e-8
    y = (y - y_mean) / y_std
    a = (fit * x).T @ x / n + ridge * jnp.eye(x.shape[1])
    weights = jax.scipy.linalg.solve(a, (fit * x).T @ y / n, assume_a="pos")
    error = (held * (y - x @ weights) ** 2).sum(0)
    centre = (held * y).sum(0) / jnp.maximum(held.sum(), 1)
    return 1 - error / jnp.maximum((held * (y - centre) ** 2).sum(0), 1e-8)
