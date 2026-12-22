"""The rover task on Isaac Lab: motion, range scan, RSSI, reward, resets.

Everything runs on the simulator device with masks, so a step never waits for the host. The learner
supplies the actions, the start conditions for the next episode and the RSSI noise, so all randomness
comes from the per-seed JAX streams.
"""

import contextlib

import torch
import warp as wp

from application.layouts import collision_mesh
from application.state import EPISODE, state_slices

SPAWN_CLEARANCE = 0.002  # m, above the resting height


@contextlib.contextmanager
def simulation(cfg, assets, num_rovers, device):
    """Starts Isaac Lab without Kit and yields the task."""
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from newton.solvers import SolverBase

    from application.env_cfg import scene_cfg, sim_cfg

    settings = sim_cfg(cfg, num_rovers, device)
    with launch_simulation(settings, {"headless": True}):
        sim = SimulationContext(settings)
        mesh, origins = collision_mesh(assets["layouts"], assets["config"])
        scene = InteractiveScene(scene_cfg(cfg, mesh, num_rovers))
        sim.backend_manager.request_solver_observables(SolverBase.ObservableKind.CONTACT_F, owner="application")
        sim.reset()
        scene.update(float(cfg.physics.dt))
        yield RoverTask(cfg, assets, sim, scene, mesh, origins)


@wp.kernel
def _keep_largest(forces: wp.array2d[wp.vec3], bodies: int, largest: wp.array[float]):
    i, j = wp.tid()
    wp.atomic_max(largest, i // bodies, wp.length(forces[i, j]))


def bilinear(grids, index, xy, cell):
    """Value at xy (m) of grids[index]; grid values sit at cell centres."""
    size = grids.shape[-1]
    p = (xy / cell - 0.5).clamp(0, size - 1 - 1e-4)
    low = p.long()
    f = p - low
    c, r = low[:, 0], low[:, 1]
    fx, fy = f[:, 0], f[:, 1]
    g = lambda dr, dc: grids[(*index, r + dr, c + dc)]
    return (1 - fy) * ((1 - fx) * g(0, 0) + fx * g(0, 1)) + fy * ((1 - fx) * g(1, 0) + fx * g(1, 1))


class RoverTask:
    def __init__(self, cfg, assets, sim, scene, mesh, origins):
        from isaaclab.utils.warp import convert_to_warp_mesh
        from isaaclab_newton.envs.mdp.events import RigidBodyMaterialWriter

        self.sim, self.scene, self.robot = sim, scene, scene["robot"]
        self.device = dev = self.robot.data.root_pos_w.torch.device
        self.task, self.drive = cfg.task, cfg.robot
        self.num = scene.num_envs
        self.cell = float(assets["config"]["cell"])
        self._capture_control_step(round(float(cfg.task.dt) / float(cfg.physics.dt)))
        self.contact_threshold = float(cfg.physics.contact_force_threshold)
        self.history = int(cfg.history)
        self.beams = int(cfg.task.scan_beams)
        self.slices, self.state_dim = state_slices(self.history, self.beams)
        grid = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        self.origins, self.rssi, self.geodesic = grid(origins), grid(assets["rssi"]), grid(assets["geodesic"])
        self.starts = grid(assets["starts"])
        self.wall_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=str(dev))
        self.angles = torch.arange(self.beams, device=dev) * 2 * torch.pi / self.beams - torch.pi
        self.side = grid([1.0 if n[6:8] in ("FL", "RL") else -1.0 for n in self.robot.joint_names])
        self.friction_writer = RigidBodyMaterialWriter(sim, self.robot, slice(None))
        self.everyone = torch.ones(self.num, dtype=torch.bool, device=dev)
        # Episode variables. `state` is the compact state the next action is based on.
        self.episode = torch.zeros(self.num, len(EPISODE), device=dev)
        self.t = torch.zeros(self.num, device=dev)
        self.distance = torch.zeros(self.num, device=dev)
        self.state = torch.zeros(self.num, self.state_dim, device=dev)

    def _capture_control_step(self, substeps):
        """All physics steps of one control step in one sim.step, which Isaac Lab replays as one CUDA graph. The wall
        contact force is read after every physics step; its largest value ends up in self.force."""
        manager = self.sim.backend_manager
        (sensor,) = manager.backend.contact_sensors.values()
        largest = wp.zeros(self.num, dtype=float, device=str(self.device))
        bodies = sensor.force_matrix.shape[0] // self.num

        def after_physics_step(contacts, observables, state, dt):
            sensor.update(state, contacts, observables=observables)
            wp.launch(
                _keep_largest,
                dim=sensor.force_matrix.shape,
                inputs=[sensor.force_matrix, bodies],
                outputs=[largest],
                device=largest.device,
            )

        self.force = wp.to_torch(largest)
        manager.register_post_solver_substep_callback(after_physics_step)
        manager.activate_newton_actuator_path()  # the wheel drives are part of the solver: nothing to do in between
        manager.set_decimation(substeps)
        if not manager.handles_decimation():
            raise RuntimeError("Isaac Lab does not run the whole control step at once")

    def scan(self, xy, yaw, layout):
        from isaaclab.utils.warp import raycast_mesh

        start = torch.empty(self.num, self.beams, 3, device=self.device)
        start[..., :2] = (xy + self.origins[layout])[:, None]
        start[..., 2] = float(self.task.scan_height)
        angle = yaw[:, None] + self.angles
        direction = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], -1)
        far = float(self.task.scan_range)
        distance = raycast_mesh(start, direction, self.wall_mesh, max_dist=far, return_distance=True)[1]
        return distance.clamp(max=far)

    def signal(self, xy, layout, base):
        return bilinear(self.rssi, (layout, base), xy, self.cell)

    def pack(self, xy, yaw, vel, scan, rssi, count, episode):
        layout, goal, _, base, _, friction = episode.unbind(1)
        return torch.cat(
            [
                xy,
                yaw[:, None],
                vel,
                scan,
                rssi,
                count[:, None],
                layout[:, None],
                goal[:, None],
                base[:, None],
                friction[:, None],
            ],
            1,
        )

    # ------------------------------------------------------------ resets

    def reset(self, episodes, noise, mask=None):
        """Starts new episodes where mask is True. episodes: [W, 6] (state.EPISODE); noise: [W], standard normal."""
        mask = self.everyone if mask is None else mask
        layout, goal, start, base = episodes[:, :4].long().unbind(1)
        yaw = episodes[:, 4]
        xy = self.starts[layout, goal, start]
        pose = torch.zeros(self.num, 7, device=self.device)
        pose[:, :2] = xy + self.origins[layout]
        pose[:, 2] = self._rest_height()
        pose[:, 5], pose[:, 6] = (yaw / 2).sin(), (yaw / 2).cos()  # quaternions are (x, y, z, w)
        still = torch.zeros(self.num, 6, device=self.device)
        self._write(mask, pose, still, still[:, :4], still[:, :4], episodes[:, 5])
        reading = self.signal(xy, layout, base) + float(self.task.rssi_noise_db) * noise
        rssi = torch.zeros(self.num, self.history, device=self.device)
        rssi[:, -1] = reading
        fresh = self.pack(xy, yaw, still[:, :3], self.scan(xy, yaw, layout), rssi, torch.ones_like(yaw), episodes)
        pick = lambda new, old: torch.where(mask.view(-1, *[1] * (old.dim() - 1)), new, old)
        self.state = pick(fresh, self.state)
        self.episode = pick(episodes, self.episode)
        self.t = pick(torch.zeros_like(self.t), self.t)
        self.distance = pick(bilinear(self.geodesic, (layout, goal), xy, self.cell), self.distance)
        return self.state

    @staticmethod
    def _rest_height():
        from application.env_cfg import BASE_HEIGHT

        return BASE_HEIGHT + SPAWN_CLEARANCE

    def _write(self, mask, root_pose, root_vel, joint_pos, joint_vel, friction):
        m = wp.from_torch(mask.contiguous())
        self.robot.write_root_link_pose_to_sim_mask(root_pose=root_pose, env_mask=m)
        self.robot.write_root_link_velocity_to_sim_mask(root_velocity=root_vel, env_mask=m)
        self.robot.write_joint_position_to_sim_mask(position=joint_pos, env_mask=m)
        self.robot.write_joint_velocity_to_sim_mask(velocity=joint_vel, env_mask=m)
        mu = friction[:, None].expand(-1, self.friction_writer.num_shapes)
        self.friction_writer.write_mask(mu, torch.zeros_like(mu), mask)

    def snapshot(self):
        """Everything needed to continue all episodes later (used around evaluations and in checkpoints)."""
        d = self.robot.data
        return {
            k: v.clone()
            for k, v in {
                "root_pose": d.root_link_pose_w.torch,
                "root_vel": d.root_link_vel_w.torch,
                "joint_pos": d.joint_pos.torch,
                "joint_vel": d.joint_vel.torch,
                "episode": self.episode,
                "t": self.t,
                "distance": self.distance,
                "state": self.state,
            }.items()
        }

    def restore(self, saved):
        saved = {k: torch.as_tensor(v, device=self.device).clone() for k, v in saved.items()}
        self._write(
            self.everyone,
            saved["root_pose"],
            saved["root_vel"],
            saved["joint_pos"],
            saved["joint_vel"],
            saved["episode"][:, 5],
        )
        self.episode, self.t, self.distance, self.state = (saved[k] for k in ("episode", "t", "distance", "state"))

    # ------------------------------------------------------------ step

    def step(self, action, episodes, noise):
        """action: [W, 2] in [-1, 1]; episodes: start conditions for the rovers that finish now;
        noise: [W, 2] standard normal (this step's reading, a new episode's first reading).

        Returns (next_state before any reset, record [W, R], reward, terminated, truncated). The state
        to act on next, after resets, is self.state.
        """
        task, drive = self.task, self.drive
        action = action.clamp(-1, 1)
        v_cmd = (action[:, 0] + 1) / 2 * float(task.v_max)
        w_cmd = action[:, 1] * float(task.w_max)
        turn = w_cmd * float(drive.angular_multiplier) * float(drive.wheel_separation) / 2
        target = (v_cmd[:, None] - self.side * turn[:, None]) / float(drive.wheel_radius)
        self.robot.actuators.target_command.set_velocity_mask(value=target)
        self.force.zero_()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(float(task.dt))
        force = self.force

        d = self.robot.data
        layout, goal, start, base = self.episode[:, :4].long().unbind(1)
        xy = d.root_link_pos_w.torch[:, :2] - self.origins[layout]
        qx, qy, qz, qw = d.root_link_quat_w.torch.unbind(1)
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        tilt = torch.acos((1 - 2 * (qx * qx + qy * qy)).clamp(-1, 1))
        vel = d.root_link_vel_w.torch
        c, s = yaw.cos(), yaw.sin()
        vel = torch.stack([c * vel[:, 0] + s * vel[:, 1], c * vel[:, 1] - s * vel[:, 0], vel[:, 5]], 1)

        self.t = self.t + 1
        distance = bilinear(self.geodesic, (layout, goal), xy, self.cell)
        rssi_true = self.signal(xy, layout, base)
        rssi = rssi_true + float(task.rssi_noise_db) * noise[:, 0]
        success = distance <= float(task.success_radius)
        collision = force > self.contact_threshold
        terminated = success | collision
        truncated = (self.t >= int(task.max_steps)) & ~terminated
        dt = float(task.dt)
        terms = torch.stack(
            [
                float(task.goal_reward) * success,
                float(task.progress_reward) * (self.distance - distance),
                torch.full_like(distance, -float(task.time_cost) * dt),
                -float(task.outage_cost) * dt * (rssi < float(task.outage_dbm)),
                -float(task.collision_cost) * collision,
            ],
            1,
        )

        window = self.state[:, self.slices["rssi"]]
        count = (self.state[:, self.slices["count"]][:, 0] + 1).clamp(max=self.history)
        window = torch.cat([window[:, 1:], rssi[:, None]], 1)
        next_state = self.pack(xy, yaw, vel, self.scan(xy, yaw, layout), window, count, self.episode)
        record = torch.cat(
            [
                torch.stack(
                    [
                        xy[:, 0],
                        xy[:, 1],
                        yaw,
                        vel[:, 0],
                        vel[:, 1],
                        vel[:, 2],
                        v_cmd,
                        w_cmd,
                        tilt,
                        rssi_true,
                        rssi,
                        distance,
                        force,
                    ],
                    1,
                ),
                terms,
                torch.stack([success.float(), collision.float(), truncated.float(), self.t], 1),
                self.episode[:, :4],
                self.episode[:, 5:],
            ],
            1,
        )
        self.distance, self.state = distance, next_state
        done = terminated | truncated
        if done.any():  # waits for the device, but the learner needs the state now anyway; most steps end no episode
            self.reset(episodes, noise[:, 1], mask=done)
        return next_state, record, terms.sum(1), terminated, truncated
