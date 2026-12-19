"""Evaluation file for the marker-into-tray task.

Fixes the start rotation at up to 90 degrees either way (whatever MARKER_YAW_DEG is set to), the task text forms
at 50/50 and the seed, so every policy is tested on the same starts. Everything else, including the 5 cm start
area, the light ranges and the success check, comes from MarkerTrayEnvCfg: a change to the task file changes this
test too.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.marker_tray.marker_tray_env_cfg import MarkerTrayEnvCfg

configure_seed(42)


@configclass
class MarkerTrayEvalEnvCfg(MarkerTrayEnvCfg):
    marker_yaw_range_deg: float = 90.0
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 30


TASK_ID = "Public-MarkerTray-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:MarkerTrayEvalEnvCfg"},
)
