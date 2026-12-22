"""Application study: the Isaac Lab task on CPU (application environment only).

Needs a small asset set: APP_TEST_ASSETS=<dir with app_e1_open/{layouts.json,grids.npz,radio.npz}>
(scripts/app/smoke.sh builds one).
"""

import math
import os

import numpy as np
import pytest

pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")
ASSETS = os.environ.get("APP_TEST_ASSETS")
if not ASSETS:
    pytest.skip("APP_TEST_ASSETS is not set", allow_module_level=True)

from application import config, layouts  # noqa: E402
from application.env import simulation  # noqa: E402
from application.state import COL, REWARD_TERMS  # noqa: E402

W = 8


@pytest.fixture(scope="module")
def world():
    cfg = config.compose(overrides=[f"assets_root={ASSETS}", "history=4"])
    assets = layouts.load_assets(config.assets_dir(cfg))
    with simulation(cfg, assets, W, "cpu") as env:
        yield cfg, assets, env


def episodes(assets, friction=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(assets["layouts"])
    e = np.stack(
        [
            rng.integers(0, n, W),
            rng.integers(0, 8, W),
            rng.integers(0, 32, W),
            rng.integers(0, 4, W),
            rng.uniform(-np.pi, np.pi, W),
            np.broadcast_to(friction, W),
        ],
        1,
    )
    return torch.as_tensor(e, dtype=torch.float32)


def drive(env, v, w, steps, eps):
    action = torch.tensor([[2 * v / 0.4 - 1, w]]).expand(W, 2)
    out = [env.step(action, eps, torch.zeros(W, 2))[1] for _ in range(steps)]
    return torch.stack(out).numpy()


def ray_to_prisms(layout, arena, origin, angle):
    """Analytic distance from origin to the nearest prism or arena wall edge."""
    d = np.array([math.cos(angle), math.sin(angle)])
    polys = [np.asarray(p["poly"]) for p in layout["prisms"]]
    polys.append(np.array([[0, 0], [arena, 0], [arena, arena], [0, arena]], float))
    best = math.inf
    for poly in polys:
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            e = b - a
            det = e[0] * d[1] - e[1] * d[0]
            if abs(det) < 1e-9:
                continue
            q = a - origin
            t, u = (e[0] * q[1] - e[1] * q[0]) / det, (d[0] * q[1] - d[1] * q[0]) / det
            if t >= 0 and 0 <= u <= 1:
                best = min(best, t)
    return best


def test_reset_state_scan_and_signal(world):
    cfg, assets, env = world
    eps = episodes(assets)
    state = env.reset(eps, torch.zeros(W)).numpy()
    s = env.slices
    for i in range(W):
        layout, goal, start, base = eps[i, :4].long().tolist()
        xy = assets["starts"][layout, goal, start]
        assert np.allclose(state[i, s["pose"]], [*xy, eps[i, 4]], atol=1e-6)
        angles = eps[i, 4].item() + np.arange(36) * 2 * np.pi / 36 - np.pi
        truth = [min(ray_to_prisms(assets["layouts"][layout], 10.0, xy, a), 6.0) for a in angles]
        assert np.allclose(state[i, s["scan"]], truth, atol=2e-3)
        r, c = int(xy[1] / 0.1), int(xy[0] / 0.1)
        assert state[i, s["rssi"]][-1] == pytest.approx(assets["rssi"][layout, base, r, c], abs=1e-3)
        assert state[i, s["count"]][0] == 1 and (state[i, s["rssi"]][:-1] == 0).all()


def test_driving_reward_terms_and_friction(world):
    cfg, assets, env = world
    mu = np.linspace(0.2, 0.8, W)
    eps = episodes(assets, friction=mu, seed=1)
    env.reset(eps, torch.zeros(W))
    d0 = env.distance.clone().numpy()
    rec = drive(env, 0.0, 1.0, 20, eps)
    assert (rec[:, :, COL["success"]] == 0).all() and (rec[:, :, COL["collision"]] == 0).all()
    turn = rec[10:, :, COL["w"]].mean(0)
    assert (turn > 0.3).all() and (turn < 1.2).all()
    assert turn[0] > turn[-1] * 1.1  # friction changes how far the wheels slide in a turn
    moved = np.hypot(rec[-1, :, COL["x"]] - rec[0, :, COL["x"]], rec[-1, :, COL["y"]] - rec[0, :, COL["y"]])
    assert moved.max() < 0.15
    assert rec[:, :, COL["tilt"]].max() < 0.05
    assert np.allclose(rec[:, :, COL["r_time"]], -0.02)
    assert np.allclose(rec[:, :, COL["r_progress"]].sum(0), d0 - rec[-1, :, COL["distance"]], atol=1e-5)
    out = rec[:, :, COL["rssi"]] < -80
    assert np.allclose(rec[:, :, COL["r_outage"]], -0.06 * out)
    env.reset(eps, torch.zeros(W))
    rec = drive(env, 0.4, 0.0, 10, eps)
    free = rec[-1, :, COL["collision"]] == 0
    assert np.allclose(rec[-1, free, COL["v"]], 0.4, atol=0.03)


def test_collision_ends_the_episode_and_resets(world):
    cfg, assets, env = world
    eps = episodes(assets, seed=2)
    env.reset(eps, torch.zeros(W))
    action = torch.tensor([[1.0, 0.0]]).expand(W, 2)
    hit = np.zeros(W, bool)
    for _ in range(300):
        nxt, rec, reward, term, trunc = env.step(action, eps, torch.zeros(W, 2))
        rec = rec.numpy()
        for i in np.flatnonzero(rec[:, COL["collision"]]):
            assert term[i] and rec[i, COL["r_collision"]] == -5
            # The body touches a wall: the nearest surface is closer than the half-diagonal.
            grid = assets["clear"][int(rec[i, COL["layout"]])]
            assert grid[int(rec[i, COL["y"]] / 0.1), int(rec[i, COL["x"]] / 0.1)] < 0.4
            # The state to act on next is the new episode; the transition keeps the old one.
            assert env.t[i] == 0 and env.state[i, env.slices["count"]][0] == 1
            assert not torch.allclose(nxt[i, :2], env.state[i, :2])
        assert np.allclose(rec[:, [COL[k] for k in REWARD_TERMS]].sum(1), reward.numpy(), atol=1e-6)
        hit |= rec[:, COL["collision"]] > 0
        if hit.all():
            break
    assert hit.mean() >= 0.8


def test_timeout_and_snapshot(world):
    cfg, assets, env = world
    eps = episodes(assets, seed=3)
    env.reset(eps, torch.zeros(W))
    env.t += 498
    drive(env, 0.0, 0.5, 1, eps)
    saved = env.snapshot()
    stop = torch.tensor([[-1.0, 0.5]]).expand(W, 2)
    first = env.step(stop, eps, torch.zeros(W, 2))
    assert first[4].all() and not first[3].any()
    drive(env, 0.4, 0.2, 5, eps)
    env.restore(saved)
    again = env.step(stop, eps, torch.zeros(W, 2))
    # Contact forces are not saved, so a restored step is close, not bit-exact.
    assert torch.allclose(first[0], again[0], atol=0.02)
    assert again[4].all()
