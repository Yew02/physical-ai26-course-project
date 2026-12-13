"""Per-episode evaluation metrics: stage reached, final distance, failure reason, time to success.

``scripts/rollout.py`` feeds the tracker the true object, plate and hand positions read from the
simulator before every step. They are only *read*: the policy never sees them, and no step, reset
or setting of the environment changes (the rollout contract, docs/rollout.md §4). The result is
written as the ``metrics`` field of each episode line of ``rollout.jsonl``:

``{"stage": 0-4, "final_distance_cm": {"<object>": d, ...}, "final_offset_m": {"<object>": [dx, dy], ...},
"failure_reason": "<reason>" | null,
"time_to_success_s": t | null, "objects": {"<object>": {"lifted": bool, "placed": bool}}}``

``final_offset_m`` is the object's final xy relative to the reference (the plate).

Stage: 0 = nothing lifted, 1 = an object lifted, 2 = one object placed in its target square,
3 = one placed and the other lifted, 4 = both placed (success). Either object may go first.

Failure reason of a failed episode, the first that applies, in ``FAILURE_REASONS`` order:

* ``wrong_side``: an object was lifted and ends in the other object's target square;
* ``never_grasped``: an object not in its square was never lifted more than ``lift_m``
  (an object only pushed counts here);
* ``dropped``: an object was released more than ``drop_m`` from its target square;
* ``imprecise``: released near its target square but ends outside it;
* ``timeout``: an object is still held, or still moving, when time runs out.

The final state is the one read before the episode's last step: Isaac Lab resets an env inside the
step that ends it, so the state after that step is already the next episode's start.

The task's target squares are taken from its success term (``TargetSquares.from_env_cfg``); a task
without one gets no metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FAILURE_REASONS = ("wrong_side", "never_grasped", "dropped", "imprecise", "timeout")


@dataclass(frozen=True)
class Thresholds:
    """All thresholds of the failure reasons, in one place. Check them against videos at the first evaluation."""

    lift_m: float = 0.02  # lifted: more than this above the lowest height the object has had
    hold_m: float = 0.20  # held: lifted, and the hand within this distance of the object's origin
    drop_m: float = 0.05  # dropped: released more than this from its target square
    moving_mps: float = 0.05  # still moving at the end: faster than this


THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class TargetSquares:
    """Target square of each object: centre as an xy offset from ``reference`` (an object), side ``2 * half_size``."""

    reference: str
    centres: dict[str, tuple[float, float]]
    half_size: float

    @classmethod
    def from_env_cfg(cls, env_cfg) -> "TargetSquares | None":
        """The squares of the cutlery task's success term (``cutlery_arranged``), or None for another task."""
        term = getattr(getattr(env_cfg, "terminations", None), "success", None)
        params = getattr(term, "params", None) or {}
        if not {"plate_cfg", "fork_cfg", "knife_cfg", "side_offset", "half_size"} <= set(params):
            return None
        side = float(params["side_offset"])
        return cls(
            reference=params["plate_cfg"].name,
            centres={params["fork_cfg"].name: (-side, 0.0), params["knife_cfg"].name: (side, 0.0)},
            half_size=float(params["half_size"]),
        )

    @property
    def objects(self) -> list[str]:
        return list(self.centres)


def distance_to_square(offset_xy: np.ndarray, centre: tuple[float, float], half_size: float) -> float:
    """Distance from a point (xy offset from the reference) to the square; 0 inside it."""
    outside = np.maximum(np.abs(np.asarray(offset_xy, dtype=float) - np.asarray(centre)) - half_size, 0.0)
    return float(np.hypot(*outside))


def in_square(offset_xy: np.ndarray, centre: tuple[float, float], half_size: float) -> bool:
    return bool(np.all(np.abs(np.asarray(offset_xy, dtype=float) - np.asarray(centre)) <= half_size))


@dataclass
class _EnvState:
    n_obj: int
    steps: int = 0
    z_min: np.ndarray = field(default=None)
    lifted: np.ndarray = field(default=None)
    held: np.ndarray = field(default=None)
    placed: np.ndarray = field(default=None)
    release_xy: np.ndarray = field(default=None)  # offset from the reference where each object was last let go
    pos: np.ndarray = field(default=None)
    speed: np.ndarray = field(default=None)
    ref_xy: np.ndarray = field(default=None)

    def __post_init__(self):
        n = self.n_obj
        self.z_min = np.full(n, np.inf)
        self.lifted = np.zeros(n, bool)
        self.held = np.zeros(n, bool)
        self.placed = np.zeros(n, bool)
        self.release_xy = np.full((n, 2), np.nan)
        self.pos = np.full((n, 3), np.nan)
        self.speed = np.zeros(n)
        self.ref_xy = np.zeros(2)


class EvalMetricsTracker:
    """Follows every env of a round; ``update`` before each step, ``result`` when the round ends."""

    def __init__(self, targets: TargetSquares, step_dt: float, thresholds: Thresholds = THRESHOLDS):
        self.targets = targets
        self.objects = targets.objects
        self.step_dt = step_dt
        self.th = thresholds
        self._envs: list[_EnvState] = []

    def start_round(self, num_envs: int) -> None:
        self._envs = [_EnvState(len(self.objects)) for _ in range(num_envs)]

    def update(self, pos, vel, ref_xy, hand, active) -> None:
        """One step. ``pos``/``vel``: (envs, objects, 3) in ``self.objects`` order; ``ref_xy``: (envs, 2);
        ``hand``: (envs, 3); ``active``: (envs,) bool, False for envs whose episode has ended."""
        pos, vel, ref_xy, hand, active = (np.asarray(a, dtype=float) if k < 4 else np.asarray(a, dtype=bool)
                                          for k, a in enumerate((pos, vel, ref_xy, hand, active)))
        centres = [self.targets.centres[o] for o in self.objects]
        for e, s in enumerate(self._envs):
            if not active[e]:
                continue
            s.steps += 1
            s.pos, s.ref_xy = pos[e].copy(), ref_xy[e].copy()
            s.speed = np.linalg.norm(vel[e], axis=1)
            s.z_min = np.minimum(s.z_min, pos[e, :, 2])
            up = pos[e, :, 2] - s.z_min > self.th.lift_m
            near_hand = np.linalg.norm(pos[e] - hand[e], axis=1) < self.th.hold_m
            held = up & near_hand
            s.lifted |= up
            offsets = pos[e, :, :2] - ref_xy[e]
            for k in range(len(self.objects)):
                if s.held[k] and not held[k]:
                    s.release_xy[k] = offsets[k]
                if not held[k] and not up[k] and in_square(offsets[k], centres[k], self.targets.half_size):
                    s.placed[k] = True
            s.held = held

    def result(self, e: int, status: str) -> dict:
        s = self._envs[e]
        half = self.targets.half_size
        centres = [self.targets.centres[o] for o in self.objects]
        if s.steps == 0:
            return {}
        offsets = s.pos[:, :2] - s.ref_xy
        final_cm = {o: round(100.0 * float(np.hypot(*(offsets[k] - np.asarray(centres[k])))), 2)
                    for k, o in enumerate(self.objects)}
        n = len(self.objects)
        n_placed = int(s.placed.sum())
        if status == "succeeded":
            stage = 2 * n
        else:
            others_lifted = bool((s.lifted & ~s.placed).any())
            stage = min(2 * n_placed + int(others_lifted), 2 * n - 1)
        reason = self._failure_reason(s, offsets, centres) if status == "failed" else None
        return {
            "stage": stage,
            "final_distance_cm": final_cm,
            "final_offset_m": {o: [round(float(v), 4) for v in offsets[k]] for k, o in enumerate(self.objects)},
            "failure_reason": reason,
            "time_to_success_s": round(s.steps * self.step_dt, 2) if status == "succeeded" else None,
            "objects": {o: {"lifted": bool(s.lifted[k]), "placed": bool(s.placed[k])} for k, o in enumerate(self.objects)},
        }

    def _failure_reason(self, s: _EnvState, offsets: np.ndarray, centres: list) -> str:
        half, th = self.targets.half_size, self.th
        reasons = set()
        for k in range(len(self.objects)):
            if in_square(offsets[k], centres[k], half):
                continue
            if s.lifted[k] and any(in_square(offsets[k], centres[j], half) for j in range(len(centres)) if j != k):
                reasons.add("wrong_side")
            elif not s.lifted[k]:
                reasons.add("never_grasped")
            elif s.held[k] or s.speed[k] > th.moving_mps:
                reasons.add("timeout")
            else:
                release = s.release_xy[k] if not np.isnan(s.release_xy[k]).any() else offsets[k]
                reasons.add("dropped" if distance_to_square(release, centres[k], half) > th.drop_m else "imprecise")
        if not reasons:  # both in their squares but the episode did not end as a success
            return "timeout"
        return next(r for r in FAILURE_REASONS if r in reasons)


def read_scene(env, objects: list[str], reference: str, hand_body: str = "panda_hand"):
    """The tracker's inputs from a running Isaac Lab env: positions and velocities of ``objects``,
    the reference's xy and the hand position (world frame; only differences are used)."""
    import torch

    scene = env.scene
    pos = torch.stack([scene[o].data.root_pos_w for o in objects], dim=1)
    vel = torch.stack([scene[o].data.root_lin_vel_w for o in objects], dim=1)
    ref_xy = scene[reference].data.root_pos_w[:, :2]
    robot = scene["robot"]
    ids, _ = robot.find_bodies(hand_body)
    hand = robot.data.body_pos_w[:, ids[0]]
    return tuple(t.detach().cpu().numpy() for t in (pos, vel, ref_xy, hand))
