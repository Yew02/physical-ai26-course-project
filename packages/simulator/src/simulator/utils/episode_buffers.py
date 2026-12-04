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

Camera frames of video features are kept in memory by default instead of being
written as PNG files and read back for encoding and for the episode stats; that
round trip dominated recording time. The videos are encoded from memory with
LeRobot's own encoder and options, and the stats sample the same frames, so the
dataset is the same. ``LEROBOT_FRAMES_IN_MEMORY=0`` restores the PNG files. Memory use
is about 55 MB per second of episode, camera and environment at 640x480 and 60 fps
(4.4 GB per environment for a 40 s episode with two cameras). When the free memory drops
below ``LEROBOT_MIN_FREE_MEMORY_GB`` (default 4), further frames are written as PNG
files as before, so a machine with less memory records more slowly instead of failing.

Only needs ``lerobot``; IsaacLab is not imported, so this is testable on the host.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

TEMP_EPISODE_INDEX = 1_000_000
"""Episode index of environment 0's unsaved buffer; environment ``i`` uses this + ``i``."""

_FRAMES: dict[str, np.ndarray] = {}
"""In-memory camera frames, keyed by the PNG path LeRobot would have written (HWC uint8)."""
_STATS_LOADER_INSTALLED = False


def _install_stats_loader() -> None:
    """Let LeRobot's episode stats read in-memory frames (other paths are read from disk as before)."""
    global _STATS_LOADER_INSTALLED
    if _STATS_LOADER_INSTALLED:
        return
    import lerobot.datasets.compute_stats as compute_stats

    original = compute_stats.load_image_as_numpy

    def load_image_as_numpy(fpath, dtype=np.float32, channel_first=True):
        frame = _FRAMES.get(str(fpath))
        if frame is None:
            return original(fpath, dtype=dtype, channel_first=channel_first)
        image = np.array(frame, dtype=dtype)  # same steps as LeRobot's loader
        if channel_first:
            image = np.transpose(image, (2, 0, 1))
        if np.issubdtype(dtype, np.floating):
            image /= 255.0
        return image

    compute_stats.load_image_as_numpy = load_image_as_numpy
    _STATS_LOADER_INSTALLED = True


def _available_memory_gb() -> float | None:
    """Free memory the system can still hand out (Linux MemAvailable), or None if unknown."""
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return None


class _MemoryGuard:
    """Says when frames must go to disk: free memory below LEROBOT_MIN_FREE_MEMORY_GB (checked every 64 frames)."""

    def __init__(self) -> None:
        self.min_free_gb = float(os.environ.get("LEROBOT_MIN_FREE_MEMORY_GB", "4"))
        self._calls = 0
        self._low = False
        self._warned = False

    def low(self) -> bool:
        if self._calls % 64 == 0:
            free = _available_memory_gb()
            self._low = free is not None and free < self.min_free_gb
            if self._low and not self._warned:
                print(f"[episode_buffers] free memory {free:.1f} GB < {self.min_free_gb:g} GB: writing further "
                      "camera frames as PNG files (slower). Use fewer --num_envs to keep them in memory.")
                self._warned = True
        self._calls += 1
        return self._low


def _load_frame(path: str) -> np.ndarray:
    """A frame from memory, else the PNG file it was written to (frames spilled to disk when memory was low)."""
    frame = _FRAMES.get(path)
    if frame is not None:
        return frame
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _as_uint8_hwc(image) -> np.ndarray:
    if hasattr(image, "cpu"):
        image = image.cpu().numpy()
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):  # as LeRobot's write_image does for float images
        image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    return np.array(image, dtype=np.uint8, copy=True)


def _encode_from_memory(paths: list[str], video_path: Path, fps: int, vcodec: str, encoder_threads) -> None:
    """LeRobot's encode_video_frames with frames from memory instead of PNG files (same codec and options)."""
    import av
    from lerobot.datasets.video_utils import _get_codec_options, resolve_vcodec

    vcodec = resolve_vcodec(vcodec)
    options = _get_codec_options(vcodec, 2, 30, None)  # encode_video_frames' defaults: g=2, crf=30
    if encoder_threads is not None:
        if vcodec == "libsvtav1":
            lp = f"lp={encoder_threads}"
            options["svtav1-params"] = f"{options['svtav1-params']}:{lp}" if "svtav1-params" in options else lp
        else:
            options["threads"] = str(encoder_threads)
    height, width = _load_frame(paths[0]).shape[:2]
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path), "w") as output:
        stream = output.add_stream(vcodec, fps, options=options)
        stream.pix_fmt, stream.width, stream.height = "yuv420p", width, height
        for path in paths:
            frame = av.VideoFrame.from_ndarray(_load_frame(path), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    if not video_path.exists():
        raise OSError(f"Video encoding did not work: {video_path}")


class EpisodeBuffers:
    def __init__(self, dataset) -> None:
        if getattr(dataset, "_streaming_encoder", None) is not None:
            raise ValueError("EpisodeBuffers needs a LeRobotDataset without streaming encoding (one encoder per dataset)")
        self.dataset = dataset
        self._buffers: dict[int, dict] = {}
        self.in_memory = os.environ.get("LEROBOT_FRAMES_IN_MEMORY", "1") != "0"
        if self.in_memory:
            _install_stats_loader()
            video_keys, original_save = set(self._video_keys()), dataset._save_image
            guard = _MemoryGuard()

            def save_image(image, fpath, compress_level=1):
                # images/<key>/episode-<i>/frame-<j>.png
                if Path(fpath).parent.parent.name in video_keys and not guard.low():
                    _FRAMES[str(fpath)] = _as_uint8_hwc(image)
                else:
                    original_save(image, fpath, compress_level)

            dataset._save_image = save_image

    def _camera_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] in ("image", "video")]

    def _image_dir(self, episode_index: int, key: str) -> Path:
        return self.dataset._get_image_file_path(episode_index, key, frame_index=0).parent

    def _remove_images(self, episode_index: int) -> None:
        # With image writer threads, queued frames could still land in the folder after it is removed.
        if getattr(self.dataset, "image_writer", None) is not None:
            self.dataset._wait_image_writer()
        for key in self._camera_keys():
            folder = self._image_dir(episode_index, key)
            self._forget(folder)
            shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _forget(folder: Path) -> None:
        prefix = str(folder) + os.sep
        for path in [p for p in _FRAMES if p.startswith(prefix)]:
            del _FRAMES[path]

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
                moved = [str(target / Path(p).name) for p in buffer[key]]
                for old, new in zip(buffer[key], moved):
                    if old in _FRAMES:
                        _FRAMES[new] = _FRAMES.pop(old)
                buffer[key] = moved
            buffer["episode_index"] = next_index
            staged.append((env_id, buffer))
            next_index += 1

        encoded = self._encode_parallel([(b["episode_index"], b) for _, b in staged])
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
                    folder = self._image_dir(index, key)
                    self._forget(folder)
                    shutil.rmtree(folder, ignore_errors=True)
                saved.append(env_id)
        finally:
            dataset._encode_temporary_episode_video = original
        return saved

    def _video_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] == "video"]

    def _encode_parallel(self, episodes: list) -> dict:
        """Encode every (video key, episode) to a temporary MP4 in threads; failures fall back to LeRobot.

        ``episodes`` are (episode index, buffer) pairs. With in-memory frames a failed encoding writes the
        frames as PNG files first, so LeRobot's own encoder can take over.
        """
        import concurrent.futures
        import tempfile

        workers = int(os.environ.get("LEROBOT_PARALLEL_ENCODE", str(min(8, os.cpu_count() or 1))))
        jobs = [(key, idx, buffer) for idx, buffer in episodes for key in self._video_keys()]
        if not jobs or (not self.in_memory and (workers <= 1 or len(jobs) <= 1)):
            return {}
        from lerobot.datasets.video_utils import encode_video_frames

        dataset = self.dataset

        def encode(job):
            key, idx, buffer = job
            out = Path(tempfile.mkdtemp(dir=dataset.root)) / f"{key}_{idx:03d}.mp4"
            if self.in_memory:
                _encode_from_memory(buffer[key], out, dataset.fps, dataset.vcodec, dataset._encoder_threads)
            else:
                encode_video_frames(self._image_dir(idx, key), out, dataset.fps, vcodec=dataset.vcodec,
                                    overwrite=True, encoder_threads=dataset._encoder_threads)
            return out

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(encode, job): job for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                key, idx, buffer = futures[future]
                try:
                    results[(key, idx)] = future.result()
                except Exception as exc:  # LeRobot encodes this one itself
                    print(f"[episode_buffers] parallel encoding of {(key, idx)} failed: {exc}")
                    if self.in_memory:
                        self._write_pngs(buffer[key])
        return results

    @staticmethod
    def _write_pngs(paths: list[str]) -> None:
        from lerobot.datasets.image_writer import write_image

        for path in paths:
            if path in _FRAMES:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                write_image(_FRAMES[path], Path(path))

    def discard(self, env_id: int) -> None:
        buffer = self._buffers.pop(env_id, None)
        if buffer is not None:
            self._remove_images(buffer["episode_index"])

    def discard_all(self) -> None:
        for env_id in list(self._buffers):
            self.discard(env_id)
