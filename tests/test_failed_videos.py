"""Failed state-machine attempts are filmed by default (``generate.py --failed_video_dir`` / ``--no_failed_videos``)."""

import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rollout_video():
    path = ROOT / "packages" / "simulator" / "src" / "simulator" / "utils" / "rollout_video.py"
    spec = importlib.util.spec_from_file_location("rollout_video", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def failed_video_dir():
    """``_failed_video_dir`` from generate.py, without importing Isaac Sim."""
    tree = ast.parse((ROOT / "scripts" / "datagen" / "generate.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_failed_video_dir")
    namespace = {"os": os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "generate.py", "exec"), namespace)
    return namespace["_failed_video_dir"]


def _args(**kw):
    base = dict(no_failed_videos=False, failed_video_dir=None, record=True, use_lerobot_recorder=True,
                lerobot_dataset_repo_id="org/contrib", dataset_file="./datasets/dataset.hdf5")
    base.update(kw)
    return SimpleNamespace(**base)


def test_keep_failed_only(rollout_video, tmp_path):
    rec = rollout_video.RolloutVideoRecorder(tmp_path, max_episodes=10**9, keep=("failed",))
    rec.start_round(5, 3)
    frame = {"front": np.zeros((3, 48, 64, 3), np.uint8), "wrist": np.zeros((3, 48, 64, 3), np.uint8)}
    for _ in range(4):
        rec.add(frame, [False] * 3)
    rec.end_round({0: "succeeded", 1: "failed", 2: "succeeded"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_006_failed.mp4"]


def test_keep_all_by_default(rollout_video, tmp_path):
    rec = rollout_video.RolloutVideoRecorder(tmp_path, max_episodes=10)
    rec.start_round(0, 2)
    rec.add({"front": np.zeros((2, 48, 64, 3), np.uint8)}, [False, False])
    rec.end_round({0: "succeeded", 1: "failed"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_000_succeeded.mp4", "episode_001_failed.mp4"]


def test_default_dir_next_to_lerobot_dataset(failed_video_dir, monkeypatch):
    monkeypatch.setenv("HF_LEROBOT_HOME", "/exp/datasets")
    # record.sh keeps its side files in datasets/<repo id>.exp, outside the uploaded dataset folder
    assert failed_video_dir(_args()) == "/exp/datasets/org/contrib.exp/failed_videos"


def test_default_dir_for_hdf5(failed_video_dir):
    assert failed_video_dir(_args(use_lerobot_recorder=False)) == "./datasets/dataset.failed_videos"


def test_explicit_dir_and_opt_out(failed_video_dir):
    assert failed_video_dir(_args(failed_video_dir="/side/failed_videos")) == "/side/failed_videos"
    assert failed_video_dir(_args(no_failed_videos=True)) is None
    assert failed_video_dir(_args(no_failed_videos=True, failed_video_dir="/x")) is None


def test_nothing_filmed_without_recording(failed_video_dir):
    assert failed_video_dir(_args(record=False)) is None
