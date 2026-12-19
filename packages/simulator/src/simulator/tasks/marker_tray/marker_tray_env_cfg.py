"""Marker into a narrow tray: the cutlery task's room, table, robot and cameras, with a rotated marker.

The marker is a 12 x 2 x 2 cm cuboid that starts up to 5 cm from MARKER_POS and rotated up to
``marker_yaw_range_deg`` either way. The tray is built from static cuboids and never moves. Its slot is
16 x 4 cm, so the marker only fits when it is within about 10 degrees of the tray's direction. The success
check accepts up to 15 degrees: a marker turned further than the slot allows cannot lie flat in it and fails the
height check instead.
"""

import math
import os

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from leisaac.utils.general_assets import parse_usd_and_create_subassets
from leisaac.utils.domain_randomization import domain_randomization
from simulator.assets.scenes.dining_room import DINING_ROOM_CFG, DINING_ROOM_USD_PATH
from simulator.tasks.cutlery_arrangement.cutlery_arrangement_env_cfg import (
    DININGTABLE_USD,
    DININGTABLE_WORLD_POS,
    DININGTABLE_WORLD_ROT,
)
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

TABLE_TOP_Z = 0.71

MARKER_SIZE: tuple[float, float, float] = (0.12, 0.02, 0.02)
# Chosen so that the wrist camera sees both the marker and the tray at the start pose.
MARKER_POS: tuple[float, float, float] = (6.90, 2.93, TABLE_TOP_Z + MARKER_SIZE[2] / 2 + 0.005)
MARKER_COLOR = (0.8, 0.1, 0.1)

TRAY_CENTER: tuple[float, float] = (7.12, 2.82)
TRAY_YAW = 0.0
TRAY_INNER_LENGTH = 0.16
TRAY_INNER_WIDTH = 0.04
TRAY_WALL = 0.01
TRAY_WALL_HEIGHT = 0.02
TRAY_BASE = 0.005
TRAY_COLOR = (0.35, 0.35, 0.4)

TRAY_OUTER_LENGTH = TRAY_INNER_LENGTH + 2 * TRAY_WALL
TRAY_OUTER_WIDTH = TRAY_INNER_WIDTH + 2 * TRAY_WALL
TRAY_BASE_Z = TABLE_TOP_Z + TRAY_BASE / 2
TRAY_WALL_Z = TABLE_TOP_Z + TRAY_BASE + TRAY_WALL_HEIGHT / 2

# Largest start rotation of the marker, in degrees either way: 90 unless the MARKER_YAW_DEG environment
# variable is set, for recording a dataset with a narrower range. The evaluation file always uses 90.
MARKER_YAW_RANGE_DEG = float(os.environ.get("MARKER_YAW_DEG", "90"))
if not 0 < MARKER_YAW_RANGE_DEG <= 90:
    raise ValueError(f"MARKER_YAW_DEG must be in (0, 90], got {MARKER_YAW_RANGE_DEG:g}")


def _tray_part(name: str, size: tuple[float, float, float], pos: tuple[float, float, float]) -> AssetBaseCfg:
    """One static cuboid of the tray. It has colliders but no rigid body, so it never moves."""
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/tray_{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=TRAY_COLOR),
        ),
    )


@configclass
class MarkerTraySceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = DINING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    diningtable: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/diningtable",
        init_state=AssetBaseCfg.InitialStateCfg(pos=DININGTABLE_WORLD_POS, rot=DININGTABLE_WORLD_ROT),
        spawn=sim_utils.UsdFileCfg(usd_path=DININGTABLE_USD),
    )

    marker: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/marker",
        init_state=RigidObjectCfg.InitialStateCfg(pos=MARKER_POS, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=MARKER_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=MARKER_COLOR),
        ),
    )

    tray_base: AssetBaseCfg = _tray_part(
        "base", (TRAY_OUTER_LENGTH, TRAY_OUTER_WIDTH, TRAY_BASE), (TRAY_CENTER[0], TRAY_CENTER[1], TRAY_BASE_Z)
    )
    tray_wall_near: AssetBaseCfg = _tray_part(
        "wall_near",
        (TRAY_OUTER_LENGTH, TRAY_WALL, TRAY_WALL_HEIGHT),
        (TRAY_CENTER[0], TRAY_CENTER[1] - (TRAY_INNER_WIDTH + TRAY_WALL) / 2, TRAY_WALL_Z),
    )
    tray_wall_far: AssetBaseCfg = _tray_part(
        "wall_far",
        (TRAY_OUTER_LENGTH, TRAY_WALL, TRAY_WALL_HEIGHT),
        (TRAY_CENTER[0], TRAY_CENTER[1] + (TRAY_INNER_WIDTH + TRAY_WALL) / 2, TRAY_WALL_Z),
    )
    tray_end_left: AssetBaseCfg = _tray_part(
        "end_left",
        (TRAY_WALL, TRAY_INNER_WIDTH, TRAY_WALL_HEIGHT),
        (TRAY_CENTER[0] - (TRAY_INNER_LENGTH + TRAY_WALL) / 2, TRAY_CENTER[1], TRAY_WALL_Z),
    )
    tray_end_right: AssetBaseCfg = _tray_part(
        "end_right",
        (TRAY_WALL, TRAY_INNER_WIDTH, TRAY_WALL_HEIGHT),
        (TRAY_CENTER[0] + (TRAY_INNER_LENGTH + TRAY_WALL) / 2, TRAY_CENTER[1], TRAY_WALL_Z),
    )


def marker_in_tray(
    env,
    marker_cfg: SceneEntityCfg,
    tray_center: tuple[float, float],
    max_offset_x: float,
    max_offset_y: float,
    max_yaw_deg: float,
    max_height: float,
) -> torch.Tensor:
    """True where the marker lies in the slot, within ``max_yaw_deg`` of the tray's direction.

    The marker looks the same from both ends, so a yaw of 180 degrees counts as aligned too.
    """
    marker = env.scene[marker_cfg.name]
    pos = marker.data.root_pos_w - env.scene.env_origins
    w, x, y, z = marker.data.root_quat_w.unbind(dim=1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw_off = torch.remainder(yaw - TRAY_YAW + math.pi / 2, math.pi) - math.pi / 2
    in_x = torch.abs(pos[:, 0] - tray_center[0]) <= max_offset_x
    in_y = torch.abs(pos[:, 1] - tray_center[1]) <= max_offset_y
    low = pos[:, 2] <= max_height
    aligned = torch.abs(yaw_off) <= math.radians(max_yaw_deg)
    return in_x & in_y & low & aligned


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(
        func=marker_in_tray,
        params={
            "marker_cfg": SceneEntityCfg("marker"),
            "tray_center": TRAY_CENTER,
            "max_offset_x": (TRAY_INNER_LENGTH - MARKER_SIZE[0]) / 2 + 0.01,
            "max_offset_y": (TRAY_INNER_WIDTH - MARKER_SIZE[1]) / 2 + 0.005,
            "max_yaw_deg": 15.0,
            "max_height": TABLE_TOP_Z + TRAY_BASE + MARKER_SIZE[2],
        },
    )


@configclass
class MarkerTrayEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: MarkerTraySceneCfg = MarkerTraySceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "put the marker in the tray."
    tracked_object_names: list[str] = ["marker"]
    recorded_yaw_names: list[str] = ["marker"]
    marker_yaw_range_deg: float = MARKER_YAW_RANGE_DEG
    fixed_object_names: list[str] = []
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = {"marker": {"name": "marker", "color": "red object"}}
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "put the {marker} in the tray."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 30

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (7.0, 2.4, 0.6)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (7.05, 4.77904, 1.16108)
        self.scene.front.offset.rot = (0.00747, 0.00888, 0.64418, 0.76479)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        parse_usd_and_create_subassets(DINING_ROOM_USD_PATH, self)

        max_yaw = math.radians(self.marker_yaw_range_deg)
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    {"marker": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-max_yaw, max_yaw)}},
                    min_distance=0.0,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
