"""State machine for the marker-into-tray task.

Seven phases: move above the marker, approach, grasp, lift, carry to the tray while turning the marker to the
tray's direction, lower it into the tray, then open the gripper while moving up. The IK is the same as in the
cutlery state machine.

The grasp yaw follows the marker's yaw, taken modulo pi so the hand turns the shorter way, plus a small random
jitter. While carrying and lowering, the hand turns by the marker's remaining yaw error to the tray, measured
every step, so a marker that slipped a little in the fingers still ends up aligned. The hand is aimed so that the
marker, not the hand, ends up over the tray.
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase
from simulator.tasks.marker_tray.marker_tray_env_cfg import (
    MARKER_SIZE,
    TABLE_TOP_Z,
    TRAY_BASE,
    TRAY_CENTER,
    TRAY_YAW,
    TerminationsCfg,
    marker_in_tray,
)

_MARKER_NAME = "marker"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01
_IK_DLS_LAMBDA_MAX = 0.1
_IK_SINGULAR_EPS = 0.04
_NULLSPACE_GAIN = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_CARRY_Z = TABLE_TOP_Z + 0.25  # hand height while lifting, carrying and retreating
_RELEASE_CLEARANCE = 0.012  # marker bottom above the tray base when the gripper opens
_GRASP_YAW_JITTER = 0.1  # rad
_LOWER_STEPS = 60  # steps to lower the marker into the tray, so it is not dropped in hard

_MARKER_REST_CENTER_Z = TABLE_TOP_Z + TRAY_BASE + MARKER_SIZE[2] / 2  # marker centre lying in the tray

_FRANKA_REST_JOINT_POS = {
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

# Steps per phase: move above, approach, grasp, lift, carry and turn, lower, release and retreat.
_PHASE_DURATIONS = (180, 130, 20, 100, 200, 100, 50)
_PHASE_NAMES = ("move_above", "approach", "grasp", "lift", "carry_turn", "lower", "release_retreat")


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    return delta * torch.clamp(max_norm / norm, max=1.0)


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_half_turn(angle: torch.Tensor) -> torch.Tensor:
    """Wrap to [-pi/2, pi/2). The marker looks the same either way round."""
    return torch.remainder(angle + math.pi / 2, math.pi) - math.pi / 2


def _find_body_index(robot, body_name: str) -> int:
    body_ids, _ = robot.find_bodies(body_name)
    return int(body_ids[0]) if len(body_ids) > 0 else -1


class MarkerTrayStateMachine(StateMachineBase):
    """Scripted Franka policy: pick up the rotated marker, turn it to the tray's direction, put it in the tray.

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = sum(_PHASE_DURATIONS) + 100

    def __init__(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._ee_body_idx = -1
        self._jacobi_body_idx = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._grasp_yaw_w: torch.Tensor | None = None
        self._success_params = dict(TerminationsCfg().success.params)

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]
        robot.write_joint_state_to_sim(position=self._rest_joint_pos, velocity=torch.zeros_like(self._rest_joint_pos))
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    def success_mask(self, env) -> torch.Tensor:
        return marker_in_tray(env, **self._success_params)

    def check_success(self, env) -> bool:
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        device = env.device
        num_envs = env.num_envs
        dtype = robot.data.body_pos_w.dtype

        marker = env.scene[_MARKER_NAME]
        marker_pos_w = marker.data.root_pos_w.clone()
        marker_yaw_w = _yaw_from_quat_wxyz(marker.data.root_quat_w)
        ee_pos_w = self._ee_pos_w(robot).clone()
        ee_yaw_w = _yaw_from_quat_wxyz(self._ee_quat_w(robot))

        tray_w = env.scene.env_origins.clone()
        tray_w[:, 0] += TRAY_CENTER[0]
        tray_w[:, 1] += TRAY_CENTER[1]

        if self._event == 0 and self._step_count == 0:
            self._initial_ee_pos_w = ee_pos_w.clone()
        if self._grasp_yaw_w is None:
            jitter = torch.empty(num_envs, device=device, dtype=dtype).uniform_(-_GRASP_YAW_JITTER, _GRASP_YAW_JITTER)
            self._grasp_yaw_w = ee_yaw_w + _wrap_half_turn(marker_yaw_w - ee_yaw_w) + jitter

        phase = self._event
        gripper = _GRIPPER_OPEN
        target_yaw = self._grasp_yaw_w
        hand_to_marker = ee_pos_w - marker_pos_w

        if phase == 0:
            target = marker_pos_w.clone()
            target[:, 2] += _HOVER_Z_OFFSET
            alpha = min(self._step_count / max(_PHASE_DURATIONS[0] - 1, 1), 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        elif phase in (1, 2):
            target = marker_pos_w.clone()
            target[:, 2] += _GRASP_Z_OFFSET
            gripper = _GRIPPER_OPEN if phase == 1 else _GRIPPER_CLOSE
        elif phase == 3:
            target = ee_pos_w.clone()
            target[:, 2] = env.scene.env_origins[:, 2] + _CARRY_Z
            gripper = _GRIPPER_CLOSE
        elif phase in (4, 5):
            target = tray_w.clone()
            target[:, :2] += hand_to_marker[:, :2]
            carry_z = env.scene.env_origins[:, 2] + _CARRY_Z
            if phase == 4:
                target[:, 2] = carry_z
            else:
                release_z = (
                    env.scene.env_origins[:, 2] + _MARKER_REST_CENTER_Z + _RELEASE_CLEARANCE + hand_to_marker[:, 2]
                )
                alpha = min(self._step_count / _LOWER_STEPS, 1.0)
                target[:, 2] = (1.0 - alpha) * carry_z + alpha * release_z
            target_yaw = ee_yaw_w + _wrap_half_turn(TRAY_YAW - marker_yaw_w)
            gripper = _GRIPPER_CLOSE
        else:
            target = ee_pos_w.clone()
            target[:, 2] = env.scene.env_origins[:, 2] + _CARRY_Z
            target_yaw = ee_yaw_w
            gripper = _GRIPPER_OPEN

        roll = torch.full((num_envs,), math.pi, device=device, dtype=dtype)
        pitch = torch.zeros(num_envs, device=device, dtype=dtype)
        target_quat_w = quat_from_euler_xyz(roll, pitch, target_yaw.to(dtype))
        return self._joint_position_franka_action(
            env, target, target_quat_w, _constant_gripper(num_envs, device, gripper)
        )

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return
        self._step_count += 1
        if self._step_count < _PHASE_DURATIONS[self._event]:
            return
        self._event += 1
        self._step_count = 0
        if self._event >= len(_PHASE_DURATIONS):
            self._episode_done = True

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._initial_ee_pos_w = None
        self._grasp_yaw_w = None

    @property
    def phase_name(self) -> str:
        return _PHASE_NAMES[min(self._event, len(_PHASE_NAMES) - 1)]

    # ------------------------------------------------------------------
    # IK / control helpers (same as CutleryArrangementStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        return robot.data.body_pos_w[:, self._ee_body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        return robot.data.body_quat_w[:, self._ee_body_idx, :]

    def _joint_position_franka_action(self, env, target_pos_w, target_quat_w, gripper_cmd) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_inv = quat_inv(robot.data.root_quat_w)
        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)
        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, axis_angle_from_quat(delta_quat_w)), _MAX_ROT_DELTA)
        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        arm_q = robot.data.joint_pos[:, self._arm_joint_ids]
        jacobian = self._ee_jacobian_root(robot)
        delta_q = self._compute_delta_joint_pos(pose_delta_root, jacobian)
        delta_q = delta_q + self._nullspace_posture_delta(arm_q, jacobian)
        joint_pos_target = self._clamp_arm_joint_pos(robot, arm_q + delta_q)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        jacobian = robot.root_physx_view.get_jacobians()[:, self._jacobi_body_idx, :, self._jacobi_joint_ids].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        sigma_min = torch.linalg.svdvals(jacobian)[:, -1]
        closeness = torch.clamp(1.0 - (sigma_min / _IK_SINGULAR_EPS) ** 2, min=0.0)
        lambda_sq = _IK_DLS_LAMBDA**2 + closeness * (_IK_DLS_LAMBDA_MAX**2 - _IK_DLS_LAMBDA**2)
        lambda_matrix = lambda_sq[:, None, None] * torch.eye(jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype)
        delta = jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        return delta.squeeze(-1)

    def _nullspace_posture_delta(self, arm_q: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        rest = self._rest_joint_pos[:, self._arm_joint_ids]
        j_pinv = torch.linalg.pinv(jacobian)
        eye = torch.eye(jacobian.shape[2], device=jacobian.device, dtype=jacobian.dtype)
        projector = eye.unsqueeze(0) - j_pinv @ jacobian
        return (projector @ (_NULLSPACE_GAIN * (rest - arm_q)).unsqueeze(-1)).squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if limits is None:
            return joint_pos
        limits = limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, limits[..., 0], limits[..., 1])

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return (_MARKER_NAME,)
