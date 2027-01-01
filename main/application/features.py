"""Compact rover states -> network inputs, on the learner's device.

One observation vector holds everything; each network reads a set of its columns:

    [ goal_rel | odometry | scan | rssi | rssi_mask ][ pose | velocity | goal | base | friction | radio | obstacles ]
      <------------- actor / symmetric critic ----->  <----------------------- true state ---------------------->

Every critic with the true state also reads the sensors: the privileged one without the RSSI history, the
privileged + history one and the oracle (actor and critic) with everything. A critic that reads the true state
only must work out the goal direction and the walls from coordinates and maps, and taught far worse in the pilot.
privileged_obs_nomaps is a trial condition: privileged_obs without the two map crops (radio, obstacles).
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt

from application.state import state_slices


class Maps(NamedTuple):
    """Per-layout arrays kept on the learner's device."""

    rssi: jnp.ndarray  # [layout, base, y, x] dBm
    occupied: jnp.ndarray  # [layout, y, x] 0/1
    clear: jnp.ndarray  # [layout, y, x] m to the nearest obstacle
    dead_distance: jnp.ndarray  # [layout, base, y, x] m to the nearest dead zone, 0 inside
    goals: jnp.ndarray  # [layout, goal, 2] m
    bases: jnp.ndarray  # [layout, base, 2] m


def make_maps(assets, outage_dbm):
    cell, free = assets["config"]["cell"], ~assets["occupied"]
    dead = (assets["rssi"] < outage_dbm) & free[:, None]
    far = np.float32(assets["config"]["arena"] * np.sqrt(2))
    distance = np.stack(
        [
            [distance_transform_edt(~d) * cell if d.any() else np.full(d.shape, far) for d in per_base]
            for per_base in dead
        ]
    )
    return Maps(
        *(
            jnp.asarray(x, jnp.float32)
            for x in (
                assets["rssi"],
                assets["occupied"],
                assets["clear"],
                distance,
                assets["goals"],
                assets["base_stations"],
            )
        )
    )


class Features:
    def __init__(self, cfg, cell):
        t = cfg.task
        self.history, self.cell = int(cfg.history), float(cell)
        self.outage, self.floor = float(t.outage_dbm), float(cfg.radio.floor_dbm)
        self.slices, self.state_dim = state_slices(self.history, int(t.scan_beams))
        n = int(t.crop_cells)
        offsets = (np.arange(n) - (n - 1) / 2) * float(t.crop_cell_size)
        self.crop = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
        self.channels, start = {}, 0
        for name, width in (
            ("goal_rel", 2),
            ("odometry", 2),
            ("scan", int(t.scan_beams)),
            ("rssi", self.history),
            ("rssi_mask", self.history),
            ("pose", 4),
            ("velocity", 3),
            ("goal", 2),
            ("base", 2),
            ("friction", 1),
            ("radio", n * n),
            ("obstacles", n * n),
        ):
            self.channels[name] = (start, start + width)
            start += width
        self.dim = start

    def inputs(self, info):
        """(columns the actor reads, columns the critic reads)."""
        history, truth = self.channels["rssi"][0], self.channels["pose"][0]
        observed, everything = tuple(range(truth)), tuple(range(self.dim))
        return {
            "symmetric": (observed, observed),
            "privileged_obs": (observed, (*range(history), *range(truth, self.dim))),
            "privileged_obs_nomaps": (observed, (*range(history), *range(truth, self.channels["radio"][0]))),
            "privileged_history_obs": (observed, everything),
            "oracle_obs": (everything, everything),
        }[info]

    def _ids(self, state):
        return (state[..., self.slices[k]][..., 0].astype(jnp.int32) for k in ("layout", "goal", "base"))

    def _cells(self, xy):
        return jnp.floor(xy / self.cell).astype(jnp.int32)

    def _lookup(self, grids, index, xy):
        """Bilinear value of grids[index] at xy, as in env.bilinear."""
        size = grids.shape[-1]
        p = jnp.clip(xy / self.cell - 0.5, 0, size - 1 - 1e-4)
        low = p.astype(jnp.int32)
        fx, fy = jnp.moveaxis(p - low, -1, 0)
        c, r = jnp.moveaxis(low, -1, 0)
        g = lambda dr, dc: grids[(*index, r + dr, c + dc)]
        return (1 - fy) * ((1 - fx) * g(0, 0) + fx * g(0, 1)) + fy * ((1 - fx) * g(1, 0) + fx * g(1, 1))

    def observe(self, state, maps):
        """[..., state_dim] -> [..., dim]."""
        s = lambda k: state[..., self.slices[k]]
        layout, goal, base = self._ids(state)
        xy, yaw = s("pose")[..., :2], s("pose")[..., 2]
        cos, sin = jnp.cos(yaw), jnp.sin(yaw)
        goal_xy, base_xy = maps.goals[layout, goal], maps.bases[layout, base]
        d = goal_xy - xy
        goal_rel = jnp.stack([cos * d[..., 0] + sin * d[..., 1], cos * d[..., 1] - sin * d[..., 0]], -1)
        mask = (jnp.arange(self.history) >= self.history - s("count")).astype(jnp.float32)
        rssi = (s("rssi") - self.outage) * mask  # unfilled readings are 0 and marked in the mask

        ahead, left = jnp.asarray(self.crop).T
        points = xy[..., None, :] + jnp.stack(
            [cos[..., None] * ahead - sin[..., None] * left, sin[..., None] * ahead + cos[..., None] * left], -1
        )
        cells, size = self._cells(points), maps.occupied.shape[-1]
        inside = jnp.all((cells >= 0) & (cells < size), -1)
        c, r = jnp.moveaxis(jnp.clip(cells, 0, size - 1), -1, 0)
        radio = jnp.where(inside, maps.rssi[layout[..., None], base[..., None], r, c], self.floor) - self.outage
        obstacles = jnp.where(inside, maps.occupied[layout[..., None], r, c], 1.0)
        return jnp.concatenate(
            [
                goal_rel,
                s("vel")[..., 0:1],
                s("vel")[..., 2:3],
                s("scan"),
                rssi,
                mask,
                xy,
                cos[..., None],
                sin[..., None],
                s("vel"),
                goal_xy,
                base_xy,
                s("friction"),
                radio,
                obstacles,
            ],
            -1,
        )

    TRUTHS = ("radio_at_pose", "base_x_rel", "base_y_rel", "friction", "dead_zone_distance", "obstacle_distance")

    def truths(self, state, maps):
        """Hidden values the knowledge probes try to read out of the networks; [..., len(TRUTHS)]."""
        layout, _, base = self._ids(state)
        pose = state[..., self.slices["pose"]]
        xy, cos, sin = pose[..., :2], jnp.cos(pose[..., 2]), jnp.sin(pose[..., 2])
        d = maps.bases[layout, base] - xy
        return jnp.stack(
            [
                self._lookup(maps.rssi, (layout, base), xy),
                cos * d[..., 0] + sin * d[..., 1],
                cos * d[..., 1] - sin * d[..., 0],
                state[..., self.slices["friction"]][..., 0],
                self._lookup(maps.dead_distance, (layout, base), xy),
                self._lookup(maps.clear, (layout,), xy),
            ],
            -1,
        )
