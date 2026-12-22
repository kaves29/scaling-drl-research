"""Application study: layout rules, grid tools and radio-map helpers (no simulator, no ray tracer)."""

import numpy as np
import pytest

from application import config, layouts, radio

CFG = config.as_dict(config.compose().layouts)


def env_layout(env, i=0):
    env_cfg = config.as_dict(config.compose(overrides=[f"app/env@env={env}"]).env)
    return layouts.make_layout(env_cfg["generator"], env_cfg["params"], CFG, (1, layouts.ENVIRONMENTS.index(env), i))


@pytest.mark.parametrize("env", layouts.ENVIRONMENTS)
def test_layout_rules(env):
    layout, g = env_layout(env)
    again, _ = env_layout(env)
    assert layout["hash"] == again["hash"] != env_layout(env, 1)[0]["hash"]
    size, cell = len(g["occupied"]), CFG["cell"]
    at = lambda grid, xy: grid[int(xy[1] / cell), int(xy[0] / cell)]
    drivable = layouts.wide_enough(g["clear"], CFG)
    assert g["goals"].shape == (CFG["goals"], 2) and g["starts"].shape == (CFG["goals"], CFG["starts"], 2)
    for goal, starts, field in zip(g["goals"], g["starts"], g["geodesic"]):
        assert np.isfinite(field).all() and at(field, goal) == 0
        for start in starts:
            path = at(field, start) + 1e-5
            assert path >= CFG["min_path"] and path >= CFG["min_path_ratio"] * np.linalg.norm(start - goal)
            # Walking downhill on the field reaches the goal through free cells: the start is connected.
            r, c = int(start[1] / cell), int(start[0] / cell)
            for _ in range(size * size):
                if field[r, c] == 0:
                    break
                window = [
                    (field[i, j], i, j)
                    for i in range(max(r - 2, 0), min(r + 3, size))
                    for j in range(max(c - 2, 0), min(c + 3, size))
                    if drivable[i, j]
                ]
                value, r2, c2 = min(window)
                assert value < field[r, c]
                r, c = r2, c2
            assert field[r, c] == 0
    for bs in layout["base_stations"]:
        assert at(g["clear"], bs) >= CFG["base_station_margin"]


def test_geodesic_goes_around_a_wall():
    drivable = np.ones((50, 50), bool)
    drivable[:40, 24:27] = False  # a wall with a gap at the top
    field = layouts.geodesic(drivable, [[5, 45]], 0.1)[0]
    assert field[5, 40] == pytest.approx(0.5, abs=1e-5)
    around = 2 * np.hypot(35, 20) * 0.1  # both legs to the wall's tip
    assert around <= field[5, 5] <= 1.05 * around
    assert field[10, 26] == pytest.approx(field[10, 27] + 0.1, abs=1e-5)  # continuous into the wall


def test_rasterize_and_clearance():
    grid = layouts.rasterize([{"poly": [[1, 1], [2, 1], [2, 3], [1, 3]]}], 50, 0.1)
    assert grid.sum() == 200 and grid[15, 15] and not grid[15, 25]
    clear = layouts.obstacle_distance(grid, 0.1)
    assert clear[15, 15] == 0
    assert clear[15, 24] == pytest.approx(0.45, abs=0.06)  # centre 2.45, wall face at 2.0
    assert clear[25, 49] == pytest.approx(0.05, abs=0.01)  # arena wall


def test_collision_mesh_tiles_are_apart():
    pytest.importorskip("trimesh")  # application environment only
    made = [env_layout("e1_open", i)[0] for i in range(3)]
    mesh, origins = layouts.collision_mesh(made, CFG)
    gaps = np.abs(origins[:, None] - origins[None]).max(-1) + np.eye(3) * 99
    assert gaps.min() >= CFG["arena"] + CFG["tile_gap"]
    assert mesh.is_watertight and mesh.bounds[0][2] < 0


def test_transmit_power_hits_target_and_local_mean_ignores_obstacles():
    rng = np.random.default_rng(0)
    gain = rng.normal(-60, 10, (5, 4, 20, 20))
    free = np.ones((5, 20, 20), bool)
    power = radio.transmit_power(gain, free, -80.0, 0.25)
    assert radio.dead_share(gain + power, free, -80.0).mean() == pytest.approx(0.25, abs=0.01)
    one = np.ones((1, 9, 9)) * 1e-6
    blocked = np.ones((9, 9), bool)
    blocked[:, 5:] = False
    one[:, :, 5:] = 1.0  # power inside an obstacle must not leak out
    assert np.allclose(radio.local_mean_db(one, blocked, 3)[:, :, :5], -60.0)


def test_radio_map_must_match_layouts(tmp_path):
    small = {**CFG, "train": 1, "heldout": 1}
    env_cfg = config.as_dict(config.compose().env)
    built = layouts.build(env_cfg, small, tmp_path)
    save = {"rssi_dbm": np.zeros((2, 4, 100, 100)), "tx_power_dbm": 0.0, "base_stations": np.zeros((2, 4, 2))}
    layouts.save_npz(tmp_path / "radio.npz", {**save, "layout_hashes": np.array([x["hash"] for x in built])})
    assert layouts.load_assets(tmp_path)["layouts"][1]["split"] == "heldout"
    layouts.save_npz(tmp_path / "radio.npz", {**save, "layout_hashes": np.array(["a", "b"])})
    with pytest.raises(ValueError, match="other layouts"):
        layouts.load_assets(tmp_path)


def test_seed_roles():
    config.compose(overrides=["seeds=[1,2]", "run_role=official"])
    for bad in (["seeds=[1]"], ["seeds=[101]", "run_role=official"], ["seeds=[101,101]"], ["info=other"]):
        with pytest.raises(ValueError):
            config.compose(overrides=bad)
