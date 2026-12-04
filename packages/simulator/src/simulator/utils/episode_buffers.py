"""One LeRobot episode buffer per parallel environment.

``LeRobotDataset`` holds a single ``episode_buffer``, and its camera frames
are written to ``images/<camera>/episode-<index>/`` as they arrive, where
``<index>`` is the episode's final index. With several environments recording
at once, every environment needs its own buffer and its own image directory,
and only the episodes that succeed may take the next index.

``EpisodeBuffers`` keeps one buffer per environment under a temporary episode
index (``TEMP_EPISODE_INDEX + env_id``). ``save(env_id)`` gives the episode the
dataset's next index, moves its images there, and saves it; ``save_many(env_ids)``
does the same for several episodes and encodes their videos in parallel; ``discard(env_id)``
drops it with its images. Environments therefore finish and save in any
order, and a failed episode in one environment leaves the others untouched.

Only needs ``lerobot``; IsaacLab is not imported, so this is testable on the host.
"""

from __future__ import annotations

import shutil
from pathlib import Path

TEMP_EPISODE_INDEX = 1_000_000
"""Episode index of environment 0's unsaved buffer; environment ``i`` uses this + ``i``."""


class EpisodeBuffers:
    def __init__(self, dataset) -> None:
        if getattr(dataset, "_streaming_encoder", None) is not None:
            raise ValueError("EpisodeBuffers needs a LeRobotDataset without streaming encoding (one encoder per dataset)")
        self.dataset = dataset
        self._buffers: dict[int, dict] = {}

    def _camera_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] in ("image", "video")]

    def _image_dir(self, episode_index: int, key: str) -> Path:
        return self.dataset._get_image_file_path(episode_index, key, frame_index=0).parent

    def _remove_images(self, episode_index: int) -> None:
        # With image writer threads, queued frames could still land in the folder after it is removed.
        if getattr(self.dataset, "image_writer", None) is not None:
            self.dataset._wait_image_writer()
        for key in self._camera_keys():
            shutil.rmtree(self._image_dir(episode_index, key), ignore_errors=True)

    def frames(self, env_id: int) -> int:
        buffer = self._buffers.get(env_id)
        return 0 if buffer is None else buffer["size"]

    def add_frame(self, env_id: int, frame: dict) -> None:
        if env_id not in self._buffers:
            temp = TEMP_EPISODE_INDEX + env_id
            # Frames of an earlier unsaved episode (e.g. after a crash) must not end up in this one.
            self._remove_images(temp)
            self._buffers[env_id] = self.dataset.create_episode_buffer(episode_index=temp)
        dataset = self.dataset
        dataset.episode_buffer = self._buffers[env_id]
        try:
            dataset.add_frame(frame)
        finally:
            self._buffers[env_id] = dataset.episode_buffer
            dataset.episode_buffer = None

    def save(self, env_id: int) -> bool:
        """Save ``env_id``'s episode as the dataset's next episode; False if it has no frame."""
        return bool(self.save_many([env_id]))

    def save_many(self, env_ids) -> list[int]:
        """Save the episodes of ``env_ids`` as the next episodes, in this order; return the env ids saved.

        The camera videos of all these episodes are encoded in parallel threads first (reading the PNG
        frames back and encoding them dominates recording time; one episode at a time leaves most CPU
        cores idle). The files are the same as LeRobot's own encoding: same encoder, same options.
        LEROBOT_PARALLEL_ENCODE=0 falls back to LeRobot's sequential encoding.
        """
        dataset = self.dataset
        if dataset.image_writer is not None:
            dataset._wait_image_writer()
        staged = []
        next_index = dataset.meta.total_episodes
        for env_id in env_ids:
            buffer = self._buffers.pop(env_id, None)
            if buffer is None or buffer["size"] == 0:
                continue
            temp = buffer["episode_index"]
            for key in self._camera_keys():
                source, target = self._image_dir(temp, key), self._image_dir(next_index, key)
                shutil.rmtree(target, ignore_errors=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                buffer[key] = [str(target / Path(p).name) for p in buffer[key]]
            buffer["episode_index"] = next_index
            staged.append((env_id, buffer))
            next_index += 1

        encoded = self._encode_parallel([b["episode_index"] for _, b in staged])
        original = dataset._encode_temporary_episode_video

        def use_encoded(video_key, episode_index):
            path = encoded.pop((video_key, episode_index), None)
            return path if path is not None else original(video_key, episode_index)

        saved = []
        dataset._encode_temporary_episode_video = use_encoded
        try:
            for env_id, buffer in staged:
                index = buffer["episode_index"]  # save_episode turns the buffer's index into an array
                dataset.episode_buffer = buffer
                dataset.save_episode(parallel_encoding=False)
                # LeRobot's own encoder removes the frames; pre-encoded ones are removed here, after the
                # episode stats (which sample the frames) were computed.
                for key in self._video_keys():
                    shutil.rmtree(self._image_dir(index, key), ignore_errors=True)
                saved.append(env_id)
        finally:
            dataset._encode_temporary_episode_video = original
        return saved

    def _video_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] == "video"]

    def _encode_parallel(self, episode_indices: list[int]) -> dict:
        """Encode every (video key, episode) to a temporary MP4 in threads; failures fall back to LeRobot."""
        import concurrent.futures
        import os
        import tempfile

        workers = int(os.environ.get("LEROBOT_PARALLEL_ENCODE", str(min(8, os.cpu_count() or 1))))
        jobs = [(key, idx) for idx in episode_indices for key in self._video_keys()]
        if workers <= 1 or len(jobs) <= 1:
            return {}
        from lerobot.datasets.video_utils import encode_video_frames

        dataset = self.dataset

        def encode(job):
            key, idx = job
            out = Path(tempfile.mkdtemp(dir=dataset.root)) / f"{key}_{idx:03d}.mp4"
            encode_video_frames(self._image_dir(idx, key), out, dataset.fps, vcodec=dataset.vcodec,
                                overwrite=True, encoder_threads=dataset._encoder_threads)
            return out

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(encode, job): job for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results[futures[future]] = future.result()
                except Exception as exc:  # LeRobot encodes this one itself
                    print(f"[episode_buffers] parallel encoding of {futures[future]} failed: {exc}")
        return results

    def discard(self, env_id: int) -> None:
        buffer = self._buffers.pop(env_id, None)
        if buffer is not None:
            self._remove_images(buffer["episode_index"])

    def discard_all(self) -> None:
        for env_id in list(self._buffers):
            self.discard(env_id)
