"""Fixed episode starts for evaluation (``scripts/rollout.py --starts <list.jsonl>``), and the stress-test list.

A start list is JSON Lines, one start per line, in the frame of the rollout log's ``factors``:

``{"object_position": {"<object>": [x, y], ...}, "lighting": {"<light>": [intensity, color_temperature]},
"beyond": "<which condition lies beyond the recording range>"}``

Positions are relative to the env origin, metres; only x and y are set (the height and rotation stay as
the reset left them). After the evaluation file's own reset has run, ``apply_starts`` moves the objects
and sets the lights, then renders and reads the observation again, as the reset itself does.

``stress_starts`` builds the stress-test list (docs/TODO_eval.md): each start has exactly one condition
up to ``widen_m`` beyond the recording range, so a failure can be put down to that condition. Never
record data in the stress-test range: it would no longer measure generalization.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path


def read_starts(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for k, row in enumerate(rows):
        if "object_position" not in row and "lighting" not in row:
            raise ValueError(f"{path}:{k + 1}: a start needs object_position and/or lighting")
    return rows


def write_starts(path: str | Path, starts: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(s) + "\n" for s in starts))


def apply_starts(env, starts: list[dict], env_ids: list[int]) -> dict:
    """Set the start ``starts[k]`` in env ``env_ids[k]`` right after a reset; return the new observation.

    Mirrors the end of ``ManagerBasedEnv.reset``: write the state to the simulation, re-render, and
    compute the observation, so the first image the policy sees already shows the new start.
    """
    import torch

    from .scene_factors import env_prims

    scene = env.scene
    by_object: dict[str, list[tuple[int, list[float]]]] = {}
    for env_id, start in zip(env_ids, starts):
        for name, xy in start.get("object_position", {}).items():
            by_object.setdefault(name, []).append((env_id, xy))
        for name, (intensity, temperature) in start.get("lighting", {}).items():
            prim = env_prims(scene, name, [env_id])[0]
            prim.GetAttribute("inputs:intensity").Set(float(intensity))
            prim.GetAttribute("inputs:enableColorTemperature").Set(True)
            prim.GetAttribute("inputs:colorTemperature").Set(float(temperature))
    for name, items in by_object.items():
        obj = scene[name]
        ids = torch.tensor([e for e, _ in items], device=env.device, dtype=torch.long)
        pose = torch.cat([obj.data.root_pos_w[ids], obj.data.root_quat_w[ids]], dim=1).clone()
        xy = torch.tensor([v[:2] for _, v in items], device=env.device, dtype=pose.dtype)
        pose[:, :2] = scene.env_origins[ids, :2] + xy
        obj.write_root_pose_to_sim(pose, env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(len(items), 6, device=env.device), env_ids=ids)
    scene.write_data_to_sim()
    env.sim.forward()
    ids = torch.tensor(list(env_ids), device=env.device, dtype=torch.long)
    for sensor in scene.sensors.values():
        sensor.reset(ids)  # marks the camera images outdated, so they are read again after the render below
    for _ in range(max(1, getattr(env.cfg, "num_rerenders_on_reset", 0) or 0)):
        env.sim.render()
    env.obs_buf = env.observation_manager.compute()
    return env.obs_buf


# --- stress-test list ---------------------------------------------------------------------------------

Box = tuple[float, float, float, float]  # x0, x1, y0, y1


@dataclass
class StressConfig:
    """Recording ranges (env frame) and what the stress test widens. Values of the cutlery task are in
    ``CUTLERY_STRESS``; keep them in step with the task configuration's domain randomization."""

    record: dict[str, Box]
    widen: dict[str, list[str]]  # object -> sides widened: "-x", "+x", "-y", "+y"
    light_record: tuple[tuple[float, float], tuple[float, float]]  # (intensity), (colour temperature)
    light_beyond: tuple[list[tuple[float, float]], list[tuple[float, float]]]
    robot_base_xy: tuple[float, float]
    max_reach_m: float
    plate_xy: tuple[float, float]
    plate_radius_m: float
    # Each object's footprint on the table: (x0, x1, y0, y1) around its origin, in the env frame at its start
    # rotation. Knife and fork footprints must not touch. "On the plate" is judged by the origin (where the
    # hand grasps): the fork's long handle lies over the plate in many official evaluation starts too.
    footprints: dict[str, Box]
    target_offsets: dict[str, tuple[float, float]]  # target square centres, offset from the plate centre
    target_half_m: float
    min_gap_m: float = 0.01  # between the two footprints
    light: str = "rect_light"
    widen_m: float = 0.04
    min_beyond_m: float = 0.005  # a start in a strip lies at least this far beyond the recording range
    counts: dict[str, int] = field(default_factory=dict)  # starts per condition ("knife -x", ..., "light")


CUTLERY_STRESS = StressConfig(
    # cutlery_arrangement_env_cfg.py, v2: knife (6.95, 3.15) + x(-0.07, 0.05), y(-0.05, 0.05);
    # fork (7.05, 3.05) + x(-0.05, 0.07), y(-0.07, 0.05).
    record={"knife": (6.88, 7.00, 3.10, 3.20), "fork": (7.00, 7.12, 2.98, 3.10)},
    # The inner sides (x = 7.00, y = 3.10) would let the two objects start on each other; the knife's far
    # side (+y) is beyond the arm's reach.
    widen={"knife": ["-x"], "fork": ["+x", "-y"]},
    light_record=((2000.0, 9000.0), (2800.0, 6800.0)),
    # 10 below/above the recording range at least, so a rounded value never lands on its edge
    light_beyond=([(1500.0, 1990.0), (9010.0, 10000.0)], [(2500.0, 2790.0), (6810.0, 7200.0)]),
    robot_base_xy=(7.00, 2.40),
    max_reach_m=0.79,  # the downward hand reaches about 0.807 m when lifting; keep 1.7 cm in hand
    plate_xy=(7.00, 2.90),
    # Measured on the VM (USD bounding boxes, 2026-12-13): plate 7.3 cm across; fork 19.7 cm long from
    # 14.6 cm behind (-y) its origin to 5.1 cm in front; knife 16.7 cm, turned 180 degrees, so from 12.6 cm
    # behind its origin to 4.2 cm in front.
    plate_radius_m=0.037,
    footprints={"fork": (-0.0126, 0.0148, -0.1458, 0.0510), "knife": (-0.0126, 0.0120, -0.1256, 0.0416)},
    target_offsets={"fork": (-0.12, 0.0), "knife": (0.12, 0.0)},  # success term: side_offset 0.12
    target_half_m=0.05,
    counts={"knife -x": 8, "fork +x": 7, "fork -y": 7, "light": 8},
)


def _strip(box: Box, side: str, widen_m: float, gap_m: float = 0.0) -> Box:
    """The strip up to ``widen_m`` beyond ``side`` of ``box``, starting ``gap_m`` beyond it."""
    x0, x1, y0, y1 = box
    return {"-x": (x0 - widen_m, x0 - gap_m, y0, y1), "+x": (x1 + gap_m, x1 + widen_m, y0, y1),
            "-y": (x0, x1, y0 - widen_m, y0 - gap_m), "+y": (x0, x1, y1 + gap_m, y1 + widen_m)}[side]


def _uniform(rng: random.Random, box: Box) -> list[float]:
    return [round(rng.uniform(box[0], box[1]), 4), round(rng.uniform(box[2], box[3]), 4)]


def _footprint(cfg: StressConfig, name: str, xy) -> Box:
    x0, x1, y0, y1 = cfg.footprints[name]
    return xy[0] + x0, xy[0] + x1, xy[1] + y0, xy[1] + y1


def _box_gap(a: Box, b: Box) -> float:
    """Distance between two boxes (0 when they overlap)."""
    dx = max(a[0] - b[1], b[0] - a[1], 0.0)
    dy = max(a[2] - b[3], b[2] - a[3], 0.0)
    return math.hypot(dx, dy)


def start_problems(start: dict, cfg: StressConfig) -> list[str]:
    """Why a start cannot be used (empty when it can): out of reach, touching the plate, already in a target
    square (the metrics would read it as placed or on the wrong side), or knife and fork too close."""
    problems = []
    pos = start["object_position"]
    px, py = cfg.plate_xy
    for name, (x, y) in pos.items():
        if math.dist((x, y), cfg.robot_base_xy) > cfg.max_reach_m:
            problems.append(f"{name} beyond reach")
        x0, x1, _, _ = cfg.footprints[name]
        if math.dist((x, y), (px, py)) < cfg.plate_radius_m + max(-x0, x1):
            problems.append(f"{name} on the plate")
        for target, (tx, ty) in cfg.target_offsets.items():
            if abs(x - px - tx) <= cfg.target_half_m and abs(y - py - ty) <= cfg.target_half_m:
                problems.append(f"{name} in the {target}'s target square")
    names = list(pos)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if _box_gap(_footprint(cfg, a, pos[a]), _footprint(cfg, b, pos[b])) < cfg.min_gap_m:
                problems.append(f"{a} and {b} too close")
    return problems


def stress_starts(cfg: StressConfig = CUTLERY_STRESS, seed: int = 0, max_tries: int = 10000) -> list[dict]:
    """The stress-test starts: per condition in ``cfg.counts``, that condition beyond the recording range and
    everything else inside it; unusable starts (``start_problems``) are drawn again."""
    rng = random.Random(seed)
    (i_rec, t_rec), (i_out, t_out) = cfg.light_record, cfg.light_beyond
    starts = []
    for condition, count in cfg.counts.items():
        made = 0
        for _ in range(max_tries):
            if made == count:
                break
            pos = {name: _uniform(rng, box) for name, box in cfg.record.items()}
            light = [round(rng.uniform(*i_rec)), round(rng.uniform(*t_rec))]
            if condition == "light":
                light = [round(rng.uniform(*rng.choice(i_out))), round(rng.uniform(*rng.choice(t_out)))]
            else:
                name, side = condition.split()
                pos[name] = _uniform(rng, _strip(cfg.record[name], side, cfg.widen_m, cfg.min_beyond_m))
            start = {"object_position": pos, "lighting": {cfg.light: light}, "beyond": condition}
            if not start_problems(start, cfg):
                starts.append(start)
                made += 1
        if made < count:
            raise RuntimeError(f"only {made} of {count} usable starts for '{condition}'")
    return starts


# --- generalization test ------------------------------------------------------------------------------

# Groups of the generalization test (report Section "Generalization test"): name -> (kind, starts, args).
# Each start changes one condition beyond the recording range and keeps everything else inside it.
#   "pos":   one object in the strip from args[2] to args[3] m beyond side args[1] of its range
#   "light": lighting outside the recorded range
#   "swap":  knife and fork exchange x ranges (knife right of the fork), each keeps its own y band
CUTLERY_GENERALIZATION: dict[str, tuple[str, int, tuple]] = {
    "G1 near: knife -x": ("pos", 10, ("knife", "-x", 0.005, 0.04)),
    "G1 near: fork +x": ("pos", 10, ("fork", "+x", 0.005, 0.04)),
    "G1 near: fork -y": ("pos", 10, ("fork", "-y", 0.005, 0.04)),
    "G2 far: knife -x": ("pos", 10, ("knife", "-x", 0.04, 0.08)),
    "G2 far: fork +x": ("pos", 10, ("fork", "+x", 0.04, 0.08)),
    "G2 far: fork -y": ("pos", 10, ("fork", "-y", 0.04, 0.08)),
    "G3 light": ("light", 10, ()),
    "G4 swap": ("swap", 10, ()),
}


def generalization_starts(cfg: StressConfig = CUTLERY_STRESS, groups=None, seed: int = 0,
                          max_tries: int = 100000) -> list[dict]:
    """The generalization-test starts, ``groups`` (default ``CUTLERY_GENERALIZATION``) in order; unusable
    starts (``start_problems``) are drawn again. Raises if a group cannot be filled."""
    groups = CUTLERY_GENERALIZATION if groups is None else groups
    rng = random.Random(seed)
    (i_rec, t_rec), (i_out, t_out) = cfg.light_record, cfg.light_beyond
    starts = []
    for name, (kind, count, args) in groups.items():
        made = 0
        for _ in range(max_tries):
            if made == count:
                break
            pos = {o: _uniform(rng, box) for o, box in cfg.record.items()}
            light = [round(rng.uniform(*i_rec)), round(rng.uniform(*t_rec))]
            if kind == "pos":
                obj, side, gap, widen = args
                pos[obj] = _uniform(rng, _strip(cfg.record[obj], side, widen, gap))
            elif kind == "light":
                light = [round(rng.uniform(*rng.choice(i_out))), round(rng.uniform(*rng.choice(t_out)))]
            elif kind == "swap":
                (kx0, kx1, ky0, ky1), (fx0, fx1, fy0, fy1) = cfg.record["knife"], cfg.record["fork"]
                pos = {"knife": _uniform(rng, (fx0, fx1, ky0, ky1)), "fork": _uniform(rng, (kx0, kx1, fy0, fy1))}
            else:
                raise ValueError(f"unknown group kind {kind!r}")
            start = {"object_position": pos, "lighting": {cfg.light: light}, "beyond": name}
            if not start_problems(start, cfg):
                starts.append(start)
                made += 1
        if made < count:
            raise RuntimeError(f"{name}: only {made} of {count} usable starts in {max_tries} tries")
    return starts
