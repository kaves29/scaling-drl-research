"""Videos of the rover in the simulator: the training scene and physics, filmed with Newton's camera sensor.

    python scripts/app/record.py --out /abs/dir [--env e1_open ...] [--frames 100]
    python scripts/app/record.py --out /abs/dir --run /abs/run_dir --assets /abs/assets [--episodes 20 --seconds 20]

One video per environment: the whole arena on the left, a camera following the rover on the right. Without --run the
rover takes random actions, as in the training warm-up, on layouts generated here with a distance-only signal.
With --run it films the run's newest saved policy (deterministic) on held-out layouts of the run's own assets.
With --run a panel below shows the actor's drive command and the critic's score of it, step by step.
The green dot is the goal, the red dot the base station. Runs on a GPU if there is one, else on the CPU.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["MPLBACKEND"] = "Agg"  # a Kaggle notebook names a backend that this environment does not have

import numpy as np  # noqa: E402

from benchmark import synthetic_assets  # noqa: E402

from application import config, layouts  # noqa: E402
from application.state import COL  # noqa: E402

ENVS = ["e1_open", "e2_maze", "e3_rooms", "e4_warehouse", "e5_collapse"]
WIDTH, HEIGHT = 640, 480  # of each of the two views
PANEL = 170  # height of the actor/critic panel of a --run video


def project(eye, target, point):
    """Pixel of a world point in the camera at eye looking at target (50 degree vertical field of view)."""
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    d = np.subtract(point, eye)
    scale = HEIGHT / 2 / np.tan(np.radians(25.0)) / (d @ forward)
    return WIDTH / 2 + (d @ right) * scale, HEIGHT / 2 - (d @ up) * scale


def panel(frame, action, scores, caption):
    """The frame with a strip below: the actor's command and the critic's score over this episode."""
    from PIL import Image, ImageDraw, ImageFont

    full = Image.new("RGB", (frame.width, frame.height + PANEL), "white")
    full.paste(frame, (0, 0))
    draw = ImageDraw.Draw(full)
    big, small = ImageFont.load_default(size=20), ImageFont.load_default(size=15)
    top = frame.height + 8
    draw.text((14, top), "ACTOR: drives the rover", fill=(0, 0, 0), font=big)
    # The action is in [-1, 1]^2: forward speed from 0 to full, then turning.
    for row, (label, value, start) in enumerate((("speed", (action[0] + 1) / 2, 0.0), ("turn", -action[1], 0.5))):
        y = top + 40 + 34 * row
        draw.text((14, y), label, fill=(0, 0, 0), font=small)
        draw.rectangle((90, y, 390, y + 18), outline=(150, 150, 150))
        zero = 90 + 300 * start
        end = zero + 300 * float(value) * (1 if start == 0 else 0.5)
        draw.rectangle((min(zero, end), y + 2, max(zero, end), y + 16), fill=(230, 140, 0))
    draw.text((90, top + 106), "turn bar: points the way the rover turns", fill=(90, 90, 90), font=small)
    left, right, upper, lower = WIDTH + 14, frame.width - 14, top + 30, top + 130
    draw.text((left, top), f"CRITIC: expected future reward = {scores[-1]:6.2f}   (used only in training)",
              fill=(0, 0, 0), font=big)
    low, high = min(scores), max(scores)
    span = max(high - low, 1.0)
    draw.rectangle((left, upper, right, lower), outline=(150, 150, 150))
    step = (right - left) / max(len(scores) - 1, 40)
    points = [(left + step * i, lower - (v - low) / span * (lower - upper)) for i, v in enumerate(scores)]
    if len(points) > 1:
        draw.line(points, fill=(30, 90, 200), width=3)
    draw.text((left + 4, upper + 2), f"{low + span:.1f}", fill=(90, 90, 90), font=small)
    draw.text((left + 4, lower - 18), f"{low:.1f}", fill=(90, 90, 90), font=small)
    draw.text((14, frame.height + PANEL - 22), caption, fill=(0, 0, 0), font=small)
    return full


def save(frames, stem):
    """MP4 at twice real time if ffmpeg is installed (it is on Kaggle), else a GIF."""
    if shutil.which("ffmpeg"):
        path = stem.with_suffix(".mp4")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{frames[0].width}x{frames[0].height}", "-r", "10", "-i", "-",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(path)]
        subprocess.run(command, input=b"".join(f.tobytes() for f in frames), check=True)
    else:
        path = stem.with_suffix(".gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return path


def load_policy(run, env, assets):
    """act(episode_step) -> (action, critic score) of the newest saved policy of a run."""
    import json

    import jax
    import jax.numpy as jnp
    from omegaconf import OmegaConf

    from application.agent import Learner, stack
    from application.bridge import to_jax, to_torch
    from application.features import Features, make_maps
    from application.train import load_tree

    meta = json.loads((run / "run_metadata.json").read_text())
    cfg = OmegaConf.create(meta["resolved_config"])
    seed = int(cfg.seeds[0])  # a run's stored config names its own seed only
    if meta["launches"][0]["asset_sha256"] != assets["sha256"]:
        raise SystemExit("--assets are not the layouts and radio maps this run was trained on")
    features = Features(cfg, assets["config"]["cell"])
    ranges = (assets["config"]["train"], *assets["starts"].shape[1:3], assets["rssi"].shape[1])
    learner = Learner(cfg, features, make_maps(assets, float(cfg.task.outage_dbm)), ranges)
    saved = sorted((run / "snapshots").glob("step_*.npz"))
    if not saved:
        raise SystemExit(f"{run} has no saved policy yet (snapshots are written at 50% and 100% of a run)")
    one = load_tree(saved[-1], learner._init_seed(seed, 1).replace(replay={}))
    state = stack([one])
    key = jax.random.PRNGKey(0)

    def act(t):
        action, _ = learner.act(state, to_jax(env.state)[None], jnp.int32(0), jnp.int32(t), 0.0, key)
        q = one.critic(observations=learner.normalized(one, to_jax(env.state)), actions=action[0])
        q = q[0] if isinstance(q, tuple) else q  # (values, info)
        return to_torch(action)[0], float(jnp.min(q))  # the smaller of the twin critics, as the actor update uses

    print(f"[record] policy {saved[-1].name} of {run.name}", flush=True)
    return cfg, act


def record(name, out, frames_wanted, assets_root, run=None, episodes=0, seconds=0, caption=""):
    import torch
    import warp as wp
    from PIL import Image, ImageDraw

    from application.env import simulation

    if run:
        import json

        name = json.loads((run / "run_metadata.json").read_text())["resolved_config"]["env"]["env_name"][4:]
        cfg = config.compose(overrides=[f"app/env@env={name}", f"assets_root={assets_root}"])
    else:
        cfg = config.compose(overrides=[f"app/env@env={name}", f"assets_root={assets_root}", "layouts.train=2",
                                        "layouts.heldout=1"])
        synthetic_assets(cfg)
    assets = layouts.load_assets(config.assets_dir(cfg))
    with simulation(cfg, assets, 1, "cuda:0" if torch.cuda.is_available() else "cpu") as env:
        from newton.sensors import SensorCamera

        manager, device = env.sim.backend_manager, str(env.device)
        model = manager.backend.model
        colours = model.shape_color.numpy().copy()
        for i, label in enumerate(model.shape_label):
            part = label.split("/")[-1]
            if part.startswith("tyre"):
                colours[i] = (0.05, 0.05, 0.05)
            elif part.startswith(("chassis", "rocker")):
                colours[i] = (1.0, 0.6, 0.05)
        model.shape_color.assign(wp.array(colours, dtype=wp.vec3, device=model.shape_color.device))
        camera = SensorCamera(model)
        camera.create_default_light()
        camera.set_ambient_light((0.55, 0.6, 0.7), (0.35, 0.3, 0.25))
        rays = camera.compute_camera_rays_pinhole(WIDTH, HEIGHT, fov=float(np.radians(50.0)), device=device)
        image = camera.allocate_image_color(2, WIDTH, HEIGHT)
        worlds = wp.array([0, 0], dtype=wp.int32, device=device)
        if run:
            from application.train import eval_episodes

            cfg, act = load_policy(run, env, assets)
            queue = eval_episodes(cfg, assets, "heldout", episodes)
            frames_wanted = round(seconds * 10) if seconds else episodes * int(cfg.task.max_steps)
            scores = []
        else:
            queue = np.array([[0, 0, 0, 0, 0.0, 0.5]], np.float32)
        queue = torch.as_tensor(queue, dtype=torch.float32, device=env.device)
        number, result = 0, ""
        quiet = torch.zeros(1, 2, device=env.device)
        env.reset(queue[:1], torch.zeros(1, device=env.device))
        rng = np.random.default_rng(0)

        def look(eye, target):
            forward = np.subtract(target, eye)
            forward = forward / np.linalg.norm(forward)
            right = np.cross(forward, (0, 0, 1))
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            q = wp.quat_from_matrix(wp.mat33(*np.stack([right, up, -forward], 1).flatten().tolist()))
            return wp.transformf(wp.vec3(*[float(x) for x in eye]), q)

        frames = []
        for t in range(frames_wanted + 1):
            layout, goal, _, base = (int(x) for x in queue[number % len(queue), :4])
            origin = env.origins[layout].cpu().numpy()
            if run:
                action, score = act(t)
                scores.append(score)
            else:
                action = torch.as_tensor(rng.uniform(-1, 1, (1, 2)), dtype=torch.float32, device=env.device)
            # The body poses that the camera reads are current only after a physics step.
            _, line, _, ended, timed_out = env.step(action, queue[(number + 1) % len(queue)][None], quiet)
            line = line[0].cpu().numpy()
            pos = env.robot.data.root_link_pos_w.torch[0].cpu().numpy()
            qx, qy, qz, qw = env.robot.data.root_link_quat_w.torch[0].tolist()
            yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            ahead = np.array([np.cos(yaw), np.sin(yaw), 0])
            centre = np.array([origin[0] + 5, origin[1] + 5, 0])
            views = [look(centre + (0, -7.5, 11), centre), look(pos - 1.1 * ahead + (0, 0, 2.4), pos + 0.3 * ahead)]
            state = manager.backend.state_0
            model.bvh_refit_shapes(state)
            camera.update(state, wp.array(views, dtype=wp.transformf, device=device), rays, color_image=image,
                          world_indices=worlds)
            rgb = image.numpy().view(np.uint8).reshape(2, HEIGHT, WIDTH, 4)[..., :3]
            gap = np.full((HEIGHT, 6, 3), 255, np.uint8)
            frame = Image.fromarray(np.concatenate([rgb[0], gap, rgb[1]], 1))
            draw = ImageDraw.Draw(frame)
            eye, look_at = centre + (0, -7.5, 11), centre
            for xy, colour in ((assets["goals"][layout, goal], (0, 160, 0)), (assets["base_stations"][layout, base], (220, 40, 40))):
                x, y = project(eye, look_at, (origin[0] + xy[0], origin[1] + xy[1], 0.1))
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colour)
            draw.text((8, 8), f"{name}: whole arena   green = goal, red = base station", fill=(0, 0, 0))
            signal = line[COL["rssi_true"]]
            status = f"goal {line[COL['distance']]:4.1f} m   signal {signal:4.0f} dBm"
            status += "  NO CONTACT" if signal < float(cfg.task.outage_dbm) else ""
            seconds = float(line[COL["t"]]) * float(cfg.task.dt)
            draw.text((WIDTH + 14, 8), f"episode {number + 1}   t = {seconds:5.1f} s", fill=(0, 0, 0))
            draw.text((WIDTH + 14, 22), status, fill=(0, 0, 0))
            draw.text((WIDTH + 14, 36), result, fill=(0, 0, 0))
            frames.append(panel(frame, action[0].tolist(), scores, caption) if run else frame)
            if bool(ended[0] | timed_out[0]):
                result = "last episode: " + ("GOAL REACHED" if line[COL["success"]] else "CRASHED" if line[COL["collision"]] else "TIME OUT")
                print(f"[record] episode {number + 1}: {result[14:]}", flush=True)
                number += 1
                if run:
                    scores = []
                if run and number >= episodes:
                    break
        print(f"[record] wrote {save(frames[1:], out / (f"{name}_{run.name}" if run else name))}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env", nargs="+", default=ENVS, choices=ENVS)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--run", type=Path, help="a run directory with snapshots; its environment is used")
    parser.add_argument("--assets", type=Path, help="the assets root the run was trained on (with --run)")
    parser.add_argument("--episodes", type=int, default=5, help="held-out episodes to film (with --run)")
    parser.add_argument("--seconds", type=float, default=0, help="stop the video after this long (with --run)")
    parser.add_argument("--caption", default="", help="line under the panel, for example the held-out success rate")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.run:
        if not args.assets:
            parser.error("--run needs --assets")
        record(None, args.out, 0, args.assets.resolve(), args.run.resolve(), args.episodes, args.seconds, args.caption)
        return
    if len(args.env) > 1:  # the simulator starts once per process
        for name in args.env:
            subprocess.run([sys.executable, __file__, "--out", str(args.out), "--env", name,
                            "--frames", str(args.frames)], check=True)
        return
    with tempfile.TemporaryDirectory() as tmp:
        record(args.env[0], args.out, args.frames, tmp)


if __name__ == "__main__":
    main()
