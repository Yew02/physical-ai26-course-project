"""Per-episode evaluation metrics (simulator.utils.eval_metrics) and the stress-test starts (eval_starts)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "packages" / "simulator" / "src" / "simulator" / "utils"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, UTILS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


em = _load("eval_metrics")
es = _load("eval_starts")

PLATE = np.array([7.0, 2.9])
TARGETS = em.TargetSquares(reference="plate", centres={"fork": (-0.12, 0.0), "knife": (0.12, 0.0)}, half_size=0.05)
TABLE_Z = 0.72


class Episode:
    """Builds one env's trajectory step by step: object positions, hand position, velocities."""

    def __init__(self, fork=(7.05, 3.05), knife=(6.95, 3.15)):
        self.tracker = em.EvalMetricsTracker(TARGETS, step_dt=0.1)
        self.tracker.start_round(1)
        self.pos = {"fork": np.array([*fork, TABLE_Z]), "knife": np.array([*knife, TABLE_Z])}
        self.hand = np.array([7.0, 2.6, 1.0])

    def step(self, n=1, moving=None):
        for _ in range(n):
            pos = np.stack([self.pos[o] for o in self.tracker.objects])[None]
            vel = np.zeros_like(pos)
            if moving:
                vel[0, self.tracker.objects.index(moving), 0] = 0.3
            self.tracker.update(pos, vel, PLATE[None], self.hand[None], np.array([True]))
        return self

    def carry(self, name, to_xy, release=True):
        """Lift ``name``, carry it to ``to_xy`` and (optionally) put it down there."""
        self.hand = self.pos[name] + [0, 0, 0.08]
        self.step()
        self.pos[name] = self.pos[name] + [0, 0, 0.10]
        self.hand = self.pos[name] + [0, 0, 0.08]
        self.step(3)
        self.pos[name] = np.array([*to_xy, TABLE_Z + 0.10])
        self.hand = self.pos[name] + [0, 0, 0.08]
        self.step(3)
        if release:
            self.pos[name] = np.array([*to_xy, TABLE_Z])
            self.hand = self.hand + [0, 0, 0.25]
            self.step(2)
        return self

    def result(self, status):
        return self.tracker.result(0, status)


FORK_SQUARE = tuple(PLATE + [-0.12, 0.0])
KNIFE_SQUARE = tuple(PLATE + [0.12, 0.0])


def test_success_has_stage_4_time_and_no_reason():
    ep = Episode().step(2).carry("knife", KNIFE_SQUARE).carry("fork", FORK_SQUARE)
    r = ep.result("succeeded")
    assert r["stage"] == 4 and r["failure_reason"] is None
    assert r["time_to_success_s"] == pytest.approx(ep.tracker._envs[0].steps * 0.1)
    assert r["final_distance_cm"] == {"fork": 0.0, "knife": 0.0}


def test_nothing_touched_is_never_grasped_stage_0():
    r = Episode().step(10).result("failed")
    assert r["stage"] == 0 and r["failure_reason"] == "never_grasped" and r["time_to_success_s"] is None


def test_pushed_object_counts_as_never_grasped():
    ep = Episode().step(2)
    ep.pos["knife"] = ep.pos["knife"] + [0.03, -0.02, 0.0]  # slid on the table, never lifted
    r = ep.step(2).result("failed")
    assert r["objects"]["knife"]["lifted"] is False and r["failure_reason"] == "never_grasped"


def test_stages_1_2_3():
    held = Episode().step(1).carry("knife", (7.0, 3.0), release=False)
    assert held.result("failed")["stage"] == 1
    placed = Episode().step(1).carry("knife", KNIFE_SQUARE)
    assert placed.result("failed")["stage"] == 2
    second = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", (7.0, 3.0), release=False)
    assert second.result("failed")["stage"] == 3


def test_failed_episode_never_reports_stage_4():
    ep = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", FORK_SQUARE)
    assert ep.result("failed")["stage"] == 3


def test_wrong_side_comes_first():
    ep = Episode().step(1).carry("knife", FORK_SQUARE).carry("fork", KNIFE_SQUARE)
    assert ep.result("failed")["failure_reason"] == "wrong_side"


def test_dropped_far_from_the_square():
    ep = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", (7.0, 3.1))  # 20 cm from its square
    assert ep.result("failed")["failure_reason"] == "dropped"


def test_imprecise_near_the_square():
    near = (FORK_SQUARE[0] - 0.08, FORK_SQUARE[1])  # 3 cm outside the square
    ep = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", near)
    r = ep.result("failed")
    assert r["failure_reason"] == "imprecise" and r["final_distance_cm"]["fork"] == pytest.approx(8.0)


def test_still_held_or_moving_is_timeout():
    held = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", FORK_SQUARE, release=False)
    assert held.result("failed")["failure_reason"] == "timeout"
    ep = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", (7.0, 3.1))
    ep.step(1, moving="fork")
    assert ep.result("failed")["failure_reason"] == "timeout"


def test_never_grasped_outranks_dropped():
    ep = Episode().step(1).carry("knife", (7.0, 3.3))  # knife dropped, fork never touched
    assert ep.result("failed")["failure_reason"] == "never_grasped"


def test_finished_env_is_frozen():
    tracker = em.EvalMetricsTracker(TARGETS, step_dt=0.1)
    tracker.start_round(2)
    pos = np.array([[[7.05, 3.05, TABLE_Z], [6.95, 3.15, TABLE_Z]]] * 2)
    plate, hand = np.stack([PLATE] * 2), np.array([[7.0, 2.6, 1.0]] * 2)
    tracker.update(pos, np.zeros_like(pos), plate, hand, np.array([True, True]))
    moved = pos.copy()
    moved[:, :, :2] += 0.3  # what an auto-reset would do to a finished env
    tracker.update(moved, np.zeros_like(pos), plate, hand, np.array([False, True]))
    assert tracker._envs[0].steps == 1 and tracker._envs[1].steps == 2
    assert tracker.result(0, "failed")["final_distance_cm"] != tracker.result(1, "failed")["final_distance_cm"]


def test_aborted_episode_has_no_reason():
    assert Episode().step(3).result("aborted")["failure_reason"] is None


def test_targets_from_the_cutlery_success_term():
    params = {"plate_cfg": SimpleNamespace(name="plate"), "fork_cfg": SimpleNamespace(name="fork"),
              "knife_cfg": SimpleNamespace(name="knife"), "side_offset": 0.12, "half_size": 0.05}
    cfg = SimpleNamespace(terminations=SimpleNamespace(success=SimpleNamespace(params=params)))
    assert em.TargetSquares.from_env_cfg(cfg) == TARGETS
    other = SimpleNamespace(terminations=SimpleNamespace(success=SimpleNamespace(params={"x": 1})))
    assert em.TargetSquares.from_env_cfg(other) is None


TRAY = np.array([7.12, 2.82])
MARKER_TARGETS = em.TargetSquares(reference=tuple(TRAY), centres={"marker": (0.0, 0.0)}, half_size=(0.03, 0.015),
                                  checks_alignment=True)


class MarkerEpisode:
    """One env of the marker tray task: the marker is lifted, carried and let go somewhere."""

    def __init__(self):
        self.tracker = em.EvalMetricsTracker(MARKER_TARGETS, step_dt=0.1)
        self.tracker.start_round(1)
        self.pos = np.array([7.0, 2.6, TABLE_Z])
        self.hand = np.array([7.0, 2.6, 1.0])

    def step(self, n=1):
        for _ in range(n):
            self.tracker.update(self.pos[None, None], np.zeros((1, 1, 3)), TRAY[None], self.hand[None],
                                np.array([True]))
        return self

    def carry_to(self, xy, height=0.0, release=True):
        self.hand = self.pos + [0, 0, 0.08]
        self.step()
        self.pos = self.pos + [0, 0, 0.10]
        self.hand = self.pos + [0, 0, 0.08]
        self.step(3)
        self.pos = np.array([*xy, TABLE_Z + height])
        self.hand = self.pos + [0, 0, 0.30 if release else 0.08]
        return self.step(2)


def test_targets_from_the_marker_success_term():
    params = {"marker_cfg": SimpleNamespace(name="marker"), "tray_center": (7.12, 2.82), "max_offset_x": 0.03,
              "max_offset_y": 0.015, "max_yaw_deg": 15.0, "max_height": 0.73}
    cfg = SimpleNamespace(terminations=SimpleNamespace(success=SimpleNamespace(params=params)))
    assert em.TargetSquares.from_env_cfg(cfg) == MARKER_TARGETS


def test_rectangle_target_uses_both_half_sides():
    assert em.in_square((0.025, 0.0), (0.0, 0.0), (0.03, 0.015))
    assert not em.in_square((0.0, 0.025), (0.0, 0.0), (0.03, 0.015))
    assert em.distance_to_square((0.0, 0.025), (0.0, 0.0), (0.03, 0.015)) == pytest.approx(0.01)


def test_marker_success_is_stage_2():
    r = MarkerEpisode().step(2).carry_to(TRAY).tracker.result(0, "succeeded")
    assert r["stage"] == 2 and r["failure_reason"] is None
    assert r["objects"]["marker"] == {"lifted": True, "placed": True}


def test_marker_never_grasped_and_dropped_beside_the_tray():
    assert MarkerEpisode().step(5).tracker.result(0, "failed")["failure_reason"] == "never_grasped"
    r = MarkerEpisode().step(1).carry_to(TRAY + [0.0, 0.13]).tracker.result(0, "failed")
    assert r["stage"] == 1 and r["failure_reason"] == "dropped"


def test_marker_on_the_tray_walls_is_misaligned():
    r = MarkerEpisode().step(1).carry_to(TRAY, height=0.025).tracker.result(0, "failed")
    assert r["failure_reason"] == "misaligned" and r["stage"] == 1
    assert r["objects"]["marker"]["placed"] is False and r["final_distance_cm"]["marker"] == pytest.approx(0.0)


def test_marker_still_held_over_the_slot_is_timeout():
    r = MarkerEpisode().step(1).carry_to(TRAY, height=0.025, release=False).tracker.result(0, "failed")
    assert r["failure_reason"] == "timeout"


def test_cutlery_in_both_squares_but_failed_stays_timeout():
    ep = Episode().step(1).carry("knife", KNIFE_SQUARE).carry("fork", FORK_SQUARE)
    assert ep.result("failed")["failure_reason"] == "timeout"


def test_metrics_only_read_the_simulation():
    """The rollout contract: the metrics module never writes to, steps, resets or renders the simulation."""
    tree = ast.parse((UTILS / "eval_metrics.py").read_text())
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    forbidden = {c for c in calls if c.startswith(("write_", "set_", "reset", "step", "render", "forward"))}
    assert not forbidden, forbidden


def test_rollout_reads_metrics_before_the_step_and_leaves_policy_input_alone():
    src = (ROOT / "scripts" / "rollout.py").read_text()
    loop = src[src.index("actions = policy.get_action(policy_obs_dict)"):src.index("newly_done =")]
    assert loop.index("metrics.update(") < loop.index("env.step(actions)")
    assert "policy_obs_dict" not in loop.split("metrics.update(")[1].split("\n")[0]


# --- stress-test starts ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def starts():
    return es.stress_starts(es.CUTLERY_STRESS, seed=0)


def _inside(xy, box):
    return box[0] <= xy[0] <= box[1] and box[2] <= xy[1] <= box[3]


def test_stress_counts_and_one_condition_beyond(starts):
    cfg = es.CUTLERY_STRESS
    assert len(starts) == 30
    assert {c: sum(s["beyond"] == c for s in starts) for c in cfg.counts} == cfg.counts
    (i_rec, t_rec), _ = cfg.light_record, None
    for s in starts:
        beyond = []
        for name, xy in s["object_position"].items():
            if not _inside(xy, cfg.record[name]):
                beyond.append(name)
        intensity, temperature = s["lighting"]["rect_light"]
        light_out = not (i_rec[0] <= intensity <= i_rec[1]) and not (t_rec[0] <= temperature <= t_rec[1])
        light_in = i_rec[0] <= intensity <= i_rec[1] and t_rec[0] <= temperature <= t_rec[1]
        if s["beyond"] == "light":
            assert beyond == [] and light_out
        else:
            assert beyond == [s["beyond"].split()[0]] and light_in


def test_stress_positions_within_widened_strip_and_usable(starts):
    cfg = es.CUTLERY_STRESS
    for s in starts:
        assert es.start_problems(s, cfg) == []
        if s["beyond"] != "light":
            name, side = s["beyond"].split()
            assert _inside(s["object_position"][name], es._strip(cfg.record[name], side, cfg.widen_m))
        for xy in s["object_position"].values():
            assert math.dist(xy, cfg.robot_base_xy) <= cfg.max_reach_m


def test_committed_stress_list_matches_the_generator(starts):
    committed = es.read_starts(ROOT / "exp" / "stress" / "cutlery_arrangement.jsonl")
    assert committed == json.loads(json.dumps(starts))


def test_start_problems():
    cfg = es.CUTLERY_STRESS
    far = {"object_position": {"knife": [6.84, 3.20], "fork": [7.05, 3.05]}}
    assert es.start_problems(far, cfg) == ["knife beyond reach"]
    plate = {"object_position": {"knife": [6.95, 3.15], "fork": [7.02, 2.94]}}
    assert es.start_problems(plate, cfg) == ["fork on the plate"]
    square = {"object_position": {"knife": [6.95, 3.15], "fork": [7.0795, 2.9416]}}  # seen on the VM
    assert es.start_problems(square, cfg) == ["fork in the knife's target square"]
    close = {"object_position": {"knife": [6.995, 3.15], "fork": [7.005, 3.08]}}
    assert es.start_problems(close, cfg) == ["knife and fork too close"]
    # the fork's handle over the plate is normal in the official evaluation: not "on the plate"
    official = {"object_position": {"knife": [6.95, 3.15], "fork": [7.02, 3.00]}}
    assert es.start_problems(official, cfg) == []


def test_untouched_object_in_the_other_square_is_not_wrong_side():
    ep = Episode(fork=(KNIFE_SQUARE[0], KNIFE_SQUARE[1] + 0.04)).step(5)
    assert ep.result("failed")["failure_reason"] == "never_grasped"


def test_read_starts_rejects_empty_rows(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"beyond": "x"}\n')
    with pytest.raises(ValueError):
        es.read_starts(p)


# --- generalization-test starts ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gen_starts():
    return es.generalization_starts(es.CUTLERY_STRESS, seed=0)


def test_generalization_groups_change_one_condition(gen_starts):
    cfg = es.CUTLERY_STRESS
    groups = es.CUTLERY_GENERALIZATION
    assert len(gen_starts) == sum(n for _, n, _ in groups.values())
    assert [s["beyond"] for s in gen_starts] == [g for g, (_, n, _) in groups.items() for _ in range(n)]
    (i_rec, t_rec) = cfg.light_record
    for s in gen_starts:
        assert es.start_problems(s, cfg) == []
        kind, _, args = groups[s["beyond"]]
        pos = s["object_position"]
        intensity, temperature = s["lighting"]["rect_light"]
        light_in = i_rec[0] <= intensity <= i_rec[1] and t_rec[0] <= temperature <= t_rec[1]
        assert light_in == (kind != "light")
        if kind == "pos":
            name, side, gap, widen = args
            assert _inside(pos[name], es._strip(cfg.record[name], side, widen, gap))
            other = "fork" if name == "knife" else "knife"
            assert _inside(pos[other], cfg.record[other])
        elif kind == "swap":
            assert pos["knife"][0] > pos["fork"][0]
            assert not _inside(pos["knife"], cfg.record["knife"]) and not _inside(pos["fork"], cfg.record["fork"])
        else:
            assert all(_inside(xy, cfg.record[n]) for n, xy in pos.items())


def test_generalization_far_lies_beyond_near():
    groups = es.CUTLERY_GENERALIZATION
    near = {args[:2]: args for g, (k, _, args) in groups.items() if g.startswith("G1")}
    far = {args[:2]: args for g, (k, _, args) in groups.items() if g.startswith("G2")}
    assert near.keys() == far.keys()
    for key in near:
        assert near[key][3] <= far[key][2]  # the far strip starts where the near one ends


def test_committed_generalization_list_matches_the_generator(gen_starts):
    committed = es.read_starts(ROOT / "exp" / "generalization" / "cutlery_arrangement.jsonl")
    assert committed == json.loads(json.dumps(gen_starts))
