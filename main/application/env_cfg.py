"""Isaac Lab scene: Leo Rovers in separate worlds, all sharing one static mesh of every arena.

Isaac Lab 3.1.0 (BSD-3-Clause) runs kit-less on Newton / MuJoCo-Warp. The scene follows its navigation
and wheeled-robot tasks; the per-episode wheel friction follows WheeledLab (BSD-3-Clause). The rover is
built from the numbers in the Leo Rover URDF (LeoRover/leo_common-ros2, MIT, commit e4975e1), because
Isaac Lab's URDF importer needs a package that conflicts with this Isaac Lab version.
"""

from collections.abc import Callable
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sensors import ContactSensorCfg
from pxr import Gf, UsdGeom, UsdPhysics

# URDF values. Poses are in the base_link frame, whose origin is 0.19783 m above the ground.
BASE_HEIGHT = 0.19783
LINKS = (  # mass, centre of mass, diagonal inertia of the links fixed to the base
    (1.584994, (-0.019662, 0.011643, -0.031802), (0.01042, 0.01045, 0.01817)),
    (1.387336, (0.00263, 0.14167 + 0.01346, -0.04731 - 0.06506), (0.002956, 0.02924, 0.02832)),
    (1.387336, (0.00263, -0.14167 - 0.01346, -0.04731 - 0.06506), (0.002956, 0.02924, 0.02832)),
)
WHEEL_MASS, WHEEL_INERTIA, WHEEL_WIDTH = 0.283642, (0.000391, 0.0004716, 0.000391), 0.07
WHEELS = {
    name: (0.00263 + sx * 0.15256, sy * 0.17896, -0.13533)
    for name, (sx, sy) in {"FL": (1, 1), "RL": (-1, 1), "FR": (1, -1), "RR": (-1, -1)}.items()
}
# Boxes around the URDF's chassis and rocker collision outlines: centre, size.
BASE_BOXES = {
    "chassis": ((-0.0225, 0.0, -0.043), (0.311, 0.2828, 0.098)),
    "rocker_l": ((0.00263, 0.1422, -0.0791), (0.3678, 0.101, 0.1644)),
    "rocker_r": ((0.00263, -0.1422, -0.0791), (0.3678, 0.101, 0.1644)),
}


def merged_base():
    """Mass, centre of mass and diagonal inertia of the base and both rockers as one body."""
    mass = np.array([m for m, _, _ in LINKS])
    com = np.array([c for _, c, _ in LINKS])
    centre = mass @ com / mass.sum()
    d = com - centre
    inertia = np.array([i for _, _, i in LINKS]) + mass[:, None] * ((d**2).sum(1, keepdims=True) - d**2)
    return mass.sum(), centre, inertia.sum(0)


@clone
def spawn_rover(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.utils.stage import get_current_stage

    stage = get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)

    def body(name, position, mass, com, inertia):
        xform = UsdGeom.Xform.Define(stage, f"{prim_path}/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        api = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        api.CreateMassAttr(float(mass))
        api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        api.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))

    body("base", (0, 0, 0), *merged_base())
    for name, (centre, size) in BASE_BOXES.items():
        box = UsdGeom.Cube.Define(stage, f"{prim_path}/base/{name}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*centre))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    for name, position in WHEELS.items():
        body(f"wheel_{name}", position, WHEEL_MASS, (0, 0, 0), WHEEL_INERTIA)
        tyre = UsdGeom.Cylinder.Define(stage, f"{prim_path}/wheel_{name}/tyre")
        tyre.CreateRadiusAttr(cfg.wheel_radius)
        tyre.CreateHeightAttr(WHEEL_WIDTH)
        tyre.CreateAxisAttr("Y")
        UsdPhysics.CollisionAPI.Apply(tyre.GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{prim_path}/joints/wheel_{name}_joint")
        joint.CreateBody0Rel().SetTargets([f"{prim_path}/base"])
        joint.CreateBody1Rel().SetTargets([f"{prim_path}/wheel_{name}"])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    return root


@configclass
class RoverSpawnCfg(sim_utils.SpawnerCfg):
    func: Callable = spawn_rover
    wheel_radius: float = 0.0


@configclass
class RoverSceneCfg(InteractiveSceneCfg):
    ground: AssetBaseCfg = None
    walls: AssetBaseCfg = None
    robot: ArticulationCfg = None
    contact: ContactSensorCfg = None


def scene_cfg(cfg, mesh, num_rovers):
    robot, ground = cfg.robot, float(cfg.robot.ground_friction)
    return RoverSceneCfg(
        num_envs=num_rovers,
        env_spacing=1.0,
        ground=AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.GroundPlaneCfg(
                usd_path=str(Path(__file__).with_name("ground.usda")),  # the default one is a download at every start
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=ground, dynamic_friction=ground),
            ),
        ),
        walls=AssetBaseCfg(
            prim_path="/World/walls",
            spawn=sim_utils.MeshFileCfg(
                mesh=sim_utils.MeshFileCfg.TrimeshObjectCfg(mesh=mesh),
                collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
            ),
        ),
        robot=ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=RoverSpawnCfg(wheel_radius=float(robot.wheel_radius)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, BASE_HEIGHT)),
            actuators={
                "wheels": ImplicitActuatorCfg(
                    joint_names_expr=["wheel_.*"],
                    joint_effort_limit=float(robot.effort_limit),
                    stiffness=0.0,
                    damping=float(robot.drive_damping),
                    armature=float(robot.armature),
                )
            },
        ),
        contact=ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*", filter_shape_prim_expr=["/World/walls.*"], history_length=0
        ),
    )


def sim_cfg(cfg, num_rovers, device):
    p = cfg.physics
    return SimulationCfg(
        dt=float(p.dt),
        device=device,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=int(p.max_constraints),
                nconmax=int(p.max_contacts),
                iterations=int(p.solver_iterations),
                cone="elliptic",
                impratio=float(p.impratio),
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),  # MuJoCo's own detector would replace the arena mesh by its convex hull
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=int(p.mesh_triangle_pairs) * num_rovers),
            default_shape_cfg=NewtonShapeCfg(margin=0.0),
        ),
    )
