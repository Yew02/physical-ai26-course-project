"""Tables and video choice of ``exp_tool.py wandb-eval`` (no W&B connection needed)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def exp_tool():
    spec = importlib.util.spec_from_file_location("exp_tool", ROOT / "scripts" / "exp" / "exp_tool.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_log(path: Path) -> Path:
    rows = [
        {"type": "header", "seed": 42, "eval_file": "eval/x.py", "eval_sha256": "abc"},
        {"type": "episode", "episode": 0, "status": "succeeded", "instruction": "place it",
         "factors": {"object_position": {"knife": [6.95, 3.15, 0.75]}, "lighting": {"rect_light": [5000.0, 4000.0]}}},
        {"type": "episode", "episode": 1, "status": "failed", "instruction": "place it",
         "factors": {"object_position": {"knife": [6.9, 3.2, 0.75]}, "lighting": {"rect_light": [3000.0, 6000.0]}}},
        {"type": "episode", "episode": 2, "status": "aborted", "instruction": "place it", "factors": {}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_split_rows_cover_all_specs_and_combined(exp_tool, tmp_path):
    counts = exp_tool.rollout_counts(_write_log(tmp_path / "r.jsonl"))
    assert (counts["runs"], counts["successes"], counts["aborted"]) == (2, 1, 1)
    comp = {
        "comparisons": [
            {"spec": "my_specs/object_pose.ttl", "runs": 2, "successes": 1,
             "runs_in_distribution": 1, "successes_in_distribution": 1},
            {"spec": "image_augmentation", "runs": 2, "successes": 1,
             "runs_in_distribution": 0, "successes_in_distribution": 0},
        ],
        "combined": [{"specs": ["object_pose", "image_augmentation"], "runs": 2, "successes": 1,
                      "runs_in_distribution": 0, "successes_in_distribution": 0}],
    }
    rows = exp_tool.eval_split_rows(counts, comp)
    assert rows[0] == ["all", "all", 2, 1, 0.5]
    assert ["object_pose", "in_coverage", 1, 1, 1.0] in rows
    assert ["object_pose", "out_of_coverage", 1, 0, 0.0] in rows
    # No run inside: the rate is None, not a division by zero.
    assert ["image_augmentation", "in_coverage", 0, 0, None] in rows
    assert ["combined", "out_of_coverage", 2, 1, 0.5] in rows
    assert all(len(r) == len(exp_tool.EVAL_TABLE_COLUMNS) for r in rows)


def test_split_rows_without_compare(exp_tool, tmp_path):
    counts = exp_tool.rollout_counts(_write_log(tmp_path / "r.jsonl"))
    assert exp_tool.eval_split_rows(counts, None) == [["all", "all", 2, 1, 0.5]]


def test_episode_rows_flatten_factors(exp_tool, tmp_path):
    cols, rows = exp_tool.episode_rows(_write_log(tmp_path / "r.jsonl"))
    assert cols[:3] == ["episode", "status", "instruction"]
    assert "object_position.knife[0]" in cols and "lighting.rect_light[1]" in cols
    assert len(rows) == 3 and all(len(r) == len(cols) for r in rows)
    knife_x = cols.index("object_position.knife[0]")
    assert rows[1][knife_x] == 6.9
    assert rows[2][knife_x] is None  # an episode without factors keeps empty cells


def test_pick_videos_mixes_failures_and_successes(exp_tool, tmp_path):
    names = [f"episode_{i:03d}_failed.mp4" for i in range(5)] + ["episode_007_succeeded.mp4"]
    for n in names:
        (tmp_path / n).write_bytes(b"")
    picked = [p.name for p in exp_tool.pick_videos(str(tmp_path), 3)]
    assert len(picked) == 3 and "episode_007_succeeded.mp4" in picked
    assert exp_tool.pick_videos(str(tmp_path), 0) == []
    assert exp_tool.pick_videos(str(tmp_path / "missing"), 6) == []
    assert exp_tool.pick_videos(None, 6) == []


def test_action_horizon_from_rollout_out(exp_tool, tmp_path):
    log = _write_log(tmp_path / "rollout.jsonl")
    assert exp_tool.action_horizon(log) is None  # no rollout.out
    (tmp_path / "rollout.out").write_text(
        "Local LeRobot policy is ready.\n[SyncPolicy] chunk_size=100, n_action_steps=50\n")
    assert exp_tool.action_horizon(log) == 50


def test_eval_sections(exp_tool):
    assert exp_tool.eval_sections("last_seed42_n50") == ("eval/last_seed42_n50", "eval_stress/last_seed42_n50")
    assert exp_tool.eval_sections("last_seed42_n50_h25") == ("eval_h25/last_seed42_n50",
                                                             "eval_stress_h25/last_seed42_n50")
    assert exp_tool.eval_sections("last_seed42_n50", "eval_gen") == ("eval/last_seed42_n50",
                                                                   "eval_gen/last_seed42_n50")
    assert exp_tool.eval_sections("last_seed42_n50_h50", "eval_gen")[1] == "eval_gen_h50/last_seed42_n50"


def test_metrics_rows(exp_tool):
    col = {"episodes": 30, "successes": 19, "success_rate": 0.633, "success_ci95": [0.455, 0.781],
           "mean_stage": 3.03, "median_final_distance_cm": {"fork": 0.9, "knife": 6.3},
           "median_time_to_success_s": 28.3,
           "failure_reasons": {"wrong_side": 2, "never_grasped": 8, "dropped": 0, "imprecise": 0, "timeout": 1}}
    rows = exp_tool.metrics_rows({"all": col, "beyond coverage": {"episodes": 0}, "x": None}, 25)
    assert rows == [["all", 30, 19, 0.633, 0.455, 0.781, 3.03, 0.9, 6.3, 28.3, 2, 8, 0, 0, 1, 25]]
    assert len(rows[0]) == len(exp_tool.METRICS_COLUMNS)


def test_video_title(exp_tool, tmp_path):
    rows = [{"type": "header"},
            {"type": "episode", "episode": 30, "status": "failed",
             "metrics": {"failure_reason": "dropped", "objects": {"fork": {"lifted": True, "placed": False},
                                                                  "knife": {"lifted": False, "placed": False}}}},
            {"type": "episode", "episode": 1, "status": "succeeded",
             "metrics": {"failure_reason": None, "time_to_success_s": 23.05,
                         "objects": {"fork": {"lifted": True, "placed": True}}}}]
    log = tmp_path / "rollout.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert exp_tool.video_title(Path("episode_030_failed.mp4"), log) == (
        "ep030_failed_dropped", "episode 30: failed (dropped), fork lifted, knife not lifted")
    assert exp_tool.video_title(Path("episode_001_succeeded.mp4"), log) == (
        "ep001_succeeded", "episode 1: succeeded, fork placed, 23.1 s")
