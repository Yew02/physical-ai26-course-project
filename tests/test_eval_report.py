"""Evaluation report (scripts/exp/eval_report.py): columns, interval, failure counts, figures, video choice."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp"))
import eval_report as er  # noqa: E402


def _metrics(stage, reason=None, t=None, fork=5.0, knife=5.0):
    return {"stage": stage, "failure_reason": reason, "time_to_success_s": t,
            "final_distance_cm": {"fork": fork, "knife": knife},
            "final_offset_m": {"fork": [-0.12, 0.0], "knife": [0.12, 0.01]}}


def _log(path: Path, episodes: list[tuple[str, dict]], starts: str | None = None) -> Path:
    rows = [{"type": "header", "seed": 42, "starts": starts}]
    rows += [{"type": "episode", "episode": k, "status": s, "factors": {}, "metrics": m} for k, (s, m) in enumerate(episodes)]
    rows.append({"type": "episode", "episode": len(episodes), "status": "aborted", "factors": {}})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


OFFICIAL = [("succeeded", _metrics(4, t=20.0, fork=1.0, knife=2.0)), ("failed", _metrics(0, "never_grasped")),
            ("failed", _metrics(2, "dropped")), ("failed", _metrics(3, "imprecise", fork=8.0))]


def test_wilson_interval():
    lo, hi = er.wilson(0, 50)
    assert lo == 0.0 and 0.06 < hi < 0.08
    lo, hi = er.wilson(25, 50)
    assert lo < 0.5 < hi
    assert er.wilson(0, 0) is None


def test_inside_episodes_from_combined_or_axes():
    assert er.inside_episodes(None) is None
    combined = {"combined": [{"specs": ["a", "b"], "inside_runs": [0, 2]}]}
    assert er.inside_episodes(combined) == {0, 2}
    axes = {"comparisons": [{"axes": [{"run_covered": {"0": True, "1": True, "2": False}}]},
                            {"axes": [{"run_covered": {"0": True, "1": False, "2": True}}]}]}
    assert er.inside_episodes(axes) == {0}


def test_report_columns_and_counts(tmp_path):
    official = _log(tmp_path / "official.jsonl", OFFICIAL)
    starts = tmp_path / "starts.jsonl"
    starts.write_text('{"beyond": "knife -x", "object_position": {}}\n{"beyond": "light", "lighting": {}}\n')
    stress = _log(tmp_path / "stress.jsonl", [("failed", _metrics(1, "timeout")), ("succeeded", _metrics(4, t=30.0))],
                  starts=str(starts))
    compare = tmp_path / "compare.json"
    compare.write_text(json.dumps({"combined": [{"specs": ["a", "b"], "inside_runs": [0, 1]}]}))
    report = er.write_report(tmp_path / "out", official, compare, stress)
    cols = report["columns"]
    assert cols["inside coverage"]["episodes"] == 2 and cols["inside coverage"]["successes"] == 1
    assert cols["beyond coverage"]["failure_reasons"] == {"wrong_side": 0, "never_grasped": 0, "dropped": 1,
                                                           "imprecise": 1, "timeout": 0}
    assert cols["inside coverage"]["stage_counts"] == [2, 1, 1, 1, 1]
    assert cols["stress test"]["by_condition"]["knife -x"]["successes"] == 0
    assert cols["stress test"]["median_time_to_success_s"] == 30.0
    text = (tmp_path / "out" / "report.txt").read_text()
    for needle in ("inside coverage", "beyond coverage", "stress test", "95% interval", "never_grasped", "knife -x"):
        assert needle in text
    assert (tmp_path / "out" / "figures" / "stage_funnel.png").stat().st_size > 1000
    assert (tmp_path / "out" / "figures" / "end_positions.png").stat().st_size > 1000


def test_report_without_compare_or_stress(tmp_path):
    report = er.write_report(tmp_path / "out", _log(tmp_path / "o.jsonl", OFFICIAL))
    assert set(report["columns"]) == {"all (no compare)", "stress test"}
    assert report["columns"]["all (no compare)"]["episodes"] == 4  # the aborted episode is left out
    assert "stress test" not in (tmp_path / "out" / "report.txt").read_text().splitlines()[0]


def test_failure_videos_one_per_reason_and_two_successes(tmp_path):
    episodes = [("failed", _metrics(0, "never_grasped")), ("failed", _metrics(0, "never_grasped")),
                ("succeeded", _metrics(4, t=1.0)), ("failed", _metrics(2, "dropped")),
                ("succeeded", _metrics(4, t=1.0)), ("succeeded", _metrics(4, t=1.0))]
    log = _log(tmp_path / "r.jsonl", episodes)
    videos = tmp_path / "videos"
    videos.mkdir()
    for k, (s, _) in enumerate(episodes):
        (videos / f"episode_{k:03d}_{s}.mp4").write_bytes(b"x")
    names = [p.name for p in er.failure_videos(log, videos)]
    assert names == ["episode_000_failed.mp4", "episode_002_succeeded.mp4", "episode_003_failed.mp4",
                     "episode_004_succeeded.mp4"]
    assert er.failure_videos(log, None) == []
