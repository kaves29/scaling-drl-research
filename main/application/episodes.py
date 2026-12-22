"""Step records -> per-episode tables and mission metrics (NumPy, host side).

Training rollouts, held-out evaluations and the pilots all go through these two functions, so every
number called "success" or "outage" in the study has one definition.
"""

import numpy as np

from application.state import COL, REWARD_TERMS

DONE = [COL["success"], COL["collision"], COL["timeout"]]


class EpisodeSplitter:
    """Cuts blocks of step records [T, W, R] into episodes; unfinished ones wait for the next block."""

    def __init__(self, rovers):
        self.open = [np.zeros((0, len(COL)), np.float32)] * rovers

    def add(self, block):
        """(rows [n, R] of the finished episodes, first row of each, rover of each)."""
        rows, starts, rovers, n = [], [], [], 0
        for w, before in enumerate(self.open):
            track = np.concatenate([before, block[:, w]])
            ends = np.flatnonzero(track[:, DONE].any(1)) + 1
            last = ends[-1] if len(ends) else 0
            self.open[w] = track[last:]
            if last:
                rows.append(track[:last])
                starts += [n, *(n + ends[:-1])]
                rovers += [w] * len(ends)
                n += last
        return (
            (np.concatenate(rows) if rows else np.zeros((0, len(COL)), np.float32)),
            np.array(starts, int),
            np.array(rovers, int),
        )


def episode_table(rows, starts, task, goal_rssi):
    """One value per episode for each column. goal_rssi: [layout, goal, base] true RSSI at the goals."""
    if not len(starts):
        return {}
    col = lambda name: rows[:, COL[name]].astype(np.float64)
    total = lambda x: np.add.reduceat(x, starts)
    first = lambda name: col(name)[starts]
    ends = np.append(starts[1:], len(rows))
    last = lambda name: col(name)[ends - 1]
    length = ends - starts
    dt = float(task.dt)
    out = {k: first(k).astype(int) for k in ("layout", "goal", "start", "base")}
    out.update(
        friction=first("friction"),
        length=length,
        success=last("success"),
        collision=last("collision"),
        timeout=last("timeout"),
        **{k: total(col(k)) for k in REWARD_TERMS},
    )
    out["return"] = sum(out[k] for k in REWARD_TERMS)

    for prefix, reading in (("", "rssi"), ("true_", "rssi_true")):  # the reward uses the noisy reading
        silent = col(reading) < float(task.outage_dbm)
        out[f"{prefix}outage_time"] = total(silent) * dt
        before = np.append(False, silent[:-1])
        before[starts] = False
        after = np.append(silent[1:], True)
        after[ends - 1] = True  # an outage that lasts to the end of the episode has no recovery
        out[f"{prefix}outage_entries"] = total(silent & ~before)
        out[f"{prefix}outage_recoveries"] = total(silent & ~after)
        run, longest = np.zeros(len(rows)), 0
        for i, bad in enumerate(silent):
            longest = (longest if before[i] else 0) + 1 if bad else 0
            run[i] = longest
        out[f"{prefix}longest_silence"] = np.maximum.reduceat(run, starts) * dt
    out["mean_rssi"] = total(col("rssi_true")) / length
    out["min_rssi"] = np.minimum.reduceat(col("rssi_true"), starts)

    step = np.hypot(np.diff(col("x"), prepend=0), np.diff(col("y"), prepend=0))
    step[starts] = 0
    out["path_length"] = total(step)
    travelled = total(col("r_progress")) / float(task.progress_reward) if float(task.progress_reward) else np.nan
    out["path_efficiency"] = np.where(out["success"] > 0, travelled / np.maximum(out["path_length"], 1e-6), np.nan)
    out["speed_error"] = total(np.abs(col("v") - col("v_cmd"))) / length
    out["turn_error"] = total(np.abs(col("w") - col("w_cmd"))) / length
    out["side_slip"] = total(np.abs(col("v_side"))) / length
    out["max_tilt"] = np.maximum.reduceat(col("tilt"), starts)
    out["max_contact_force"] = np.maximum.reduceat(col("force"), starts)
    out["goal_in_dead_zone"] = goal_rssi[out["layout"], out["goal"], out["base"]] < float(task.outage_dbm)
    return out


def join(tables):
    tables = [t for t in tables if t]
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]} if tables else {}


def summarize(table, task, prefix):
    """Means over episodes, W&B key -> value. avg_return / avg_length / avg_success are the core names."""
    if not table:
        return {}
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    out = {
        f"{prefix}/avg_return": mean(table["return"]),
        f"{prefix}/avg_length": mean(table["length"]),
        f"{prefix}/avg_success": mean(table["success"]),
        f"{prefix}/episodes": len(table["return"]),
    }
    for k in (
        "collision",
        "timeout",
        "outage_time",
        "outage_entries",
        "outage_recoveries",
        "longest_silence",
        "true_outage_time",
        "true_outage_entries",
        "true_outage_recoveries",
        "true_longest_silence",
        "mean_rssi",
        "min_rssi",
        "path_length",
        "path_efficiency",
        "speed_error",
        "turn_error",
        "side_slip",
        "max_tilt",
        "max_contact_force",
    ):
        out[f"{prefix}/{k}"] = mean(table[k])
    for limit in task.outage_limits:
        out[f"{prefix}/connected_success_{limit:g}s"] = mean(table["success"] * (table["outage_time"] <= limit + 1e-9))
    for k in REWARD_TERMS:
        out[f"{prefix}/reward/{k[2:]}"] = mean(table[k])
    dead = table["goal_in_dead_zone"]
    for name, chosen in (("goal_dead", dead), ("goal_live", ~dead)):
        for k in ("return", "success", "collision", "outage_time", "longest_silence", *REWARD_TERMS):
            out[f"{prefix}/{name}/{k}"] = mean(table[k][chosen]) if chosen.any() else float("nan")
    return out
