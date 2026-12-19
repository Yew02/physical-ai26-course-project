"""Object Orientation axis (start yaw per bin) through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_verification import StoreError, compare_store, format_check, format_comparison, ingest_dataset, load_spec, verify_store
from data_verification.dataset import OBJECT_POSITION_KEY_PREFIX, OBJECT_POSITION_NAMES, OBJECT_YAW_KEY_PREFIX, OBJECT_YAW_NAMES
from data_verification.graph import CP
from data_verification.rollout_log import OBJECT_POSITION_FACTOR, OBJECT_YAW_FACTOR, ROLLOUT_LOG_VERSION, read_rollout_log

SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:ObjectOrientationAxis ; cp:hasRequirement spec:req .
spec:req a cp:OrientationRequirement ;
    cp:hasTaskObject spec:marker ;
    cp:yawMin -90.0 ; cp:yawMax 90.0 ;
    cp:numBinsYaw 6 ;
    cp:minEpisodesPerCell 2 .
spec:marker a cp:TaskObject ; cp:name "marker" .
"""

FULL = [-80.0, -70.0, -50.0, -40.0, -20.0, -10.0, 10.0, 20.0, 40.0, 50.0, 70.0, 80.0]
NARROW = [-19.0, -12.0, -5.0, 3.0, 11.0, 18.0]


def write_dataset(root: Path, yaws: list[float], scalar: bool = True, frames: int = 2) -> Path:
    """One object 'marker' at a fixed position; episode i starts at yaws[i].

    ``scalar`` stores the (1,) yaw column as plain numbers, the way LeRobot writes it.
    """
    features = {
        "observation.state": {"dtype": "float32", "shape": [9], "names": None},
        f"{OBJECT_POSITION_KEY_PREFIX}marker": {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES},
        f"{OBJECT_YAW_KEY_PREFIX}marker": {"dtype": "float32", "shape": [1], "names": OBJECT_YAW_NAMES},
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    columns: dict[str, list] = {"episode_index": [], "frame_index": [], f"{OBJECT_POSITION_KEY_PREFIX}marker": [], f"{OBJECT_YAW_KEY_PREFIX}marker": []}
    for i, yaw in enumerate(yaws):
        for frame in range(frames):
            columns["episode_index"].append(i)
            columns["frame_index"].append(frame)
            columns[f"{OBJECT_POSITION_KEY_PREFIX}marker"].append([6.9, 2.93, 0.735])
            columns[f"{OBJECT_YAW_KEY_PREFIX}marker"].append(yaw + frame if scalar else [yaw + frame])
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def check(tmp_path: Path, yaws: list[float], spec_text: str = SPEC, scalar: bool = True):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", yaws, scalar), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(spec_text)
    (report,) = verify_store(store, [spec]).checks
    return store, report


def write_log(path: Path, runs: list[tuple[float | list[float], str]]) -> Path:
    """runs: (yaw, status) per run; a list yaw is written as [yaw_deg], a number as a bare number."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/marker_tray_eval.py", "eval_sha256": "0" * 64, "seed": 42}]
    for i, (yaw, status) in enumerate(runs):
        lines.append(
            {
                "type": "episode", "episode": i, "status": status,
                "factors": {OBJECT_POSITION_FACTOR: {"marker": [6.9, 2.93, 0.735]}, OBJECT_YAW_FACTOR: {"marker": yaw}},
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


@pytest.mark.parametrize("scalar", [True, False])
def test_ingest_reads_the_first_frame_yaw(tmp_path: Path, scalar: bool) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", [-30.5, 45.0], scalar), tmp_path / "stores")
    graph = store.load(store.dataset_file)
    assert [str(n) for n in graph.objects(store.dataset, CP.recordedYawObject)] == ["marker"]
    assert sorted(float(v) for v in graph.objects(None, CP.yawDeg)) == [-30.5, 45.0]


def test_full_range_passes(tmp_path: Path) -> None:
    _, report = check(tmp_path, FULL)
    assert report.passed, format_check(report)
    (axis,) = report.axes
    assert axis.axis == "object_orientation"
    assert axis.coverage[0].counts == [2, 2, 2, 2, 2, 2]


def test_narrow_range_leaves_the_outer_bins_uncovered(tmp_path: Path) -> None:
    _, report = check(tmp_path, NARROW)
    assert not report.passed
    assert report.axes[0].coverage[0].counts == [0, 0, 3, 3, 0, 0]
    uncovered = sorted(v.message for v in report.violations)
    assert len(uncovered) == 4, format_check(report)
    assert any("yaw bin -90 to -60 deg has 0 episode(s)" in m for m in uncovered)


def test_missing_yaw_column_is_reported(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "ds", FULL)
    info = json.loads((root / "meta" / "info.json").read_text())
    del info["features"][f"{OBJECT_YAW_KEY_PREFIX}marker"]
    (root / "meta" / "info.json").write_text(json.dumps(info))
    store, _ = ingest_dataset(root, tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC)
    (report,) = verify_store(store, [spec]).checks
    assert not report.passed
    assert any("no 'factor.yaw.marker' column" in e for e in report.errors)


def test_spec_todo_and_bad_range_are_rejected(tmp_path: Path) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", FULL), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC.replace("cp:numBinsYaw 6", 'cp:numBinsYaw "TODO"'))
    with pytest.raises(StoreError, match="TODO"):
        load_spec(store, spec)
    spec.write_text(SPEC.replace("cp:yawMax 90.0", "cp:yawMax -95.0"))
    with pytest.raises(StoreError, match="yawMin < yawMax"):
        load_spec(store, spec)


def test_rollout_log_reads_a_bare_number_as_one_value(tmp_path: Path) -> None:
    log = read_rollout_log(write_log(tmp_path / "run.jsonl", [(12.5, "succeeded"), ([-70.0], "failed")]))
    assert [run.object_yaws for run in log.runs] == [{"marker": 12.5}, {"marker": -70.0}]


def test_comparison_counts_successes_per_bin(tmp_path: Path) -> None:
    store, _ = check(tmp_path, NARROW)
    runs = [(-75.0, "failed"), ([-80.0], "failed"), (5.0, "succeeded"), (-8.0, "succeeded"), (15.0, "failed")]
    log = write_log(tmp_path / "rollout" / "run.jsonl", runs)
    (result,) = compare_store(store, [tmp_path / "spec.ttl"], [log]).comparisons
    assert result.passed, format_comparison(result)
    assert result.runs_in_distribution == 3
    (obj,) = result.axes[0].objects
    by_bin = {b.i: (b.runs, b.successes, b.covered) for b in obj.bins.values()}
    assert by_bin == {0: (2, 0, False), 2: (1, 1, True), 3: (2, 1, True)}
    assert any("does not cover" in w.message for w in result.warnings)
