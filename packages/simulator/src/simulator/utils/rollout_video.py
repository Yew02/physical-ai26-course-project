"""Optional per-episode MP4 videos of a rollout (front | wrist side by side).

Used by ``scripts/rollout.py --video_dir DIR --video_episodes N``: the first N
evaluation episodes are written to ``DIR/episode_<idx>_<status>.mp4``. It only
reads the camera observations the policy already receives, so it never changes
what the policy sees or the success rate.

With ``keep=("failed",)`` every episode is filmed but only the failed ones are
kept (``scripts/datagen/generate.py`` saves the state machine's failed attempts
this way, outside the dataset).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _to_uint8(img) -> np.ndarray:
    arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return arr[..., :3]


class RolloutVideoRecorder:
    def __init__(self, out_dir: str | Path, max_episodes: int, fps: int = 30, stride: int = 2,
                 cameras: tuple[str, ...] = ("front", "wrist"), scale: float = 0.5,
                 keep: tuple[str, ...] | None = None):
        self.out_dir = Path(out_dir)
        self.keep = keep  # statuses whose videos are kept (None: all)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_episodes = max_episodes
        self.fps, self.stride, self.cameras, self.scale = fps, stride, cameras, scale
        self._writers: dict[int, tuple[object, Path]] = {}
        self._step = 0

    def start_round(self, first_episode: int, batch: int) -> None:
        import imageio.v2 as imageio

        self._writers, self._step = {}, 0
        for e in range(batch):
            idx = first_episode + e
            if idx < self.max_episodes:
                path = self.out_dir / f"episode_{idx:03d}.mp4"
                self._writers[e] = (imageio.get_writer(str(path), fps=self.fps, codec="libx264",
                                                       quality=7, macro_block_size=8), path)

    def add(self, policy_obs: dict, done_mask) -> None:
        """Append the current camera images of every recorded env that has not finished yet."""
        if not self._writers:
            return
        self._step += 1
        if (self._step - 1) % self.stride:
            return
        import cv2

        for e, (writer, _) in self._writers.items():
            if bool(done_mask[e]):
                continue
            tiles = []
            for cam in self.cameras:
                if cam in policy_obs:
                    img = _to_uint8(policy_obs[cam][e])
                    h, w = img.shape[:2]
                    tiles.append(cv2.resize(img, (int(w * self.scale), int(h * self.scale))))
            if tiles:
                writer.append_data(np.concatenate(tiles, axis=1))

    def end_round(self, statuses: dict[int, str]) -> None:
        for e, (writer, path) in self._writers.items():
            writer.close()
            status = statuses.get(e, "unknown")
            if self.keep is not None and status not in self.keep:
                path.unlink(missing_ok=True)
            else:
                path.rename(path.with_name(f"{path.stem}_{status}.mp4"))
        self._writers = {}
