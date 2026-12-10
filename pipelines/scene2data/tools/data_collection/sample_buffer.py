"""In-memory per-target sample buffer that finalizes into .npy arrays."""

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from resample import resample_sample

FRAME_BYTES = 12 * 4 + 4 * 4 + 8


@dataclass(frozen=True)
class SampleCounts:
    frames: int
    rgb_frames: int
    depth_frames: int


class SampleBufferFull(RuntimeError):
    pass


class SampleBuffer:
    def __init__(self, record_color, record_depth, max_bytes=4 << 30,
                 fps=None):
        if not record_color and not record_depth:
            raise ValueError("at least one capture modality must be enabled")
        self.record_color = bool(record_color)
        self.record_depth = bool(record_depth)
        self.fps = None if fps is None else float(fps)
        self._max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._rgb = []
        self._depth = []
        self._state = []
        self._quat = []
        self._timestamps = []
        self._height = None
        self._width = None
        self._failed = False

    @property
    def frame_count(self):
        with self._lock:
            return len(self._timestamps)

    @property
    def memory_bytes(self):
        with self._lock:
            total = sum(frame.nbytes for frame in self._rgb)
            total += sum(frame.nbytes for frame in self._depth)
            total += FRAME_BYTES * len(self._timestamps)
            return total

    @property
    def max_bytes(self):
        return self._max_bytes

    def append_frame(self, rgb, depth, timestamp, state, quat):
        with self._lock:
            if self._failed:
                raise SampleBufferFull("sample buffer is already failed")
            try:
                rgb_frame, depth_frame, state_row, quat_row, stamp = \
                    self._normalize_frame(rgb, depth, timestamp, state, quat)
                pending = (
                    (rgb_frame.nbytes if rgb_frame is not None else 0)
                    + (depth_frame.nbytes if depth_frame is not None else 0)
                    + FRAME_BYTES
                )
                if self.memory_bytes + pending > self._max_bytes:
                    raise SampleBufferFull(
                        "sample buffer exceeds %d bytes" % self._max_bytes)
            except Exception:
                self._failed = True
                raise

            if rgb_frame is not None:
                self._rgb.append(rgb_frame)
            if depth_frame is not None:
                self._depth.append(depth_frame)
            self._state.append(state_row)
            self._quat.append(quat_row)
            self._timestamps.append(stamp)

    def finalize(self, output_dir):
        with self._lock:
            if self._failed:
                raise RuntimeError("sample buffer failed; refusing to finalize")
            frames = len(self._timestamps)
            if frames < 1:
                raise ValueError("sample buffer is empty")

            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            state = np.asarray(self._state, dtype=np.float32)
            timestamps = np.asarray(self._timestamps, dtype=np.float64)
            if not bool(np.all(np.diff(timestamps) > 0)):
                raise ValueError("timestamps must be strictly increasing")
            quat = np.asarray(self._quat, dtype=np.float32)
            frame_indices = np.arange(frames)
            if self.fps is not None:
                resampled = resample_sample(
                    timestamps, state[:, 0:3], state[:, 3:6], quat, self.fps)
                if resampled is None:
                    print("[resample] 跳过固定帧率重采样：源间隔过大或时长不足")
                else:
                    timestamps = resampled.timestamps
                    frame_indices = resampled.frame_indices
                    state = np.zeros((len(timestamps), 12), dtype=np.float32)
                    state[:, 0:3] = resampled.positions
                    state[:, 3:6] = resampled.velocities
                    quat = resampled.quaternions.astype(np.float32)
            self._fill_derivatives(state, timestamps)
            frames = len(timestamps)

            if self.record_color:
                selected = [self._rgb[index] for index in frame_indices]
                self._write_frames(
                    output_dir / "rgb.npy", np.uint8,
                    (frames, self._height, self._width, 3), selected)
            if self.record_depth:
                selected = [self._depth[index] for index in frame_indices]
                self._write_frames(
                    output_dir / "depth.npy", np.uint16,
                    (frames, self._height, self._width), selected)
            self._write_array(output_dir / "timestamps.npy", timestamps)

            trajectory_tmp = output_dir / "trajectory.tmp.npz"
            np.savez(
                trajectory_tmp,
                p=state[:, 0:3],
                v=state[:, 3:6],
                a=state[:, 6:9],
                j=state[:, 9:12],
                q=quat,
            )
            os.replace(trajectory_tmp, output_dir / "trajectory.npz")

            counts = SampleCounts(
                frames=frames,
                rgb_frames=frames if self.record_color else 0,
                depth_frames=frames if self.record_depth else 0,
            )
            self.clear()
            return counts

    def clear(self):
        with self._lock:
            self._rgb = []
            self._depth = []
            self._state = []
            self._quat = []
            self._timestamps = []
            self._height = None
            self._width = None

    def _normalize_frame(self, rgb, depth, timestamp, state, quat):
        stamp = float(timestamp)
        if not np.isfinite(stamp):
            raise ValueError("timestamp must be finite")

        state_row = np.asarray(state, dtype=np.float32)
        if state_row.shape != (12,):
            raise ValueError("state must have 12 values")
        if not np.all(np.isfinite(state_row)):
            raise ValueError("state must be finite")

        quat_row = np.asarray(quat, dtype=np.float32)
        if quat_row.shape != (4,):
            raise ValueError("quat must have 4 values")
        if not np.all(np.isfinite(quat_row)):
            raise ValueError("quat must be finite")
        norm = float(np.linalg.norm(quat_row))
        if norm <= 0:
            raise ValueError("quat must be non-zero")
        quat_row = quat_row / norm

        rgb_frame = None
        if self.record_color:
            if rgb is None:
                raise ValueError("rgb frame is required when record_color is on")
            rgb_frame = np.asarray(rgb)
            if rgb_frame.dtype != np.uint8 or rgb_frame.ndim != 3 \
                    or rgb_frame.shape[2] != 3:
                raise ValueError("rgb must be HxWx3 uint8")
            rgb_frame = rgb_frame.copy()
            height, width = rgb_frame.shape[:2]

        depth_frame = None
        if self.record_depth:
            if depth is None:
                raise ValueError(
                    "depth frame is required when record_depth is on")
            depth_frame = np.asarray(depth)
            if depth_frame.dtype != np.uint16 or depth_frame.ndim != 2:
                raise ValueError("depth must be HxW uint16")
            depth_frame = depth_frame.copy()
            height, width = depth_frame.shape

        if rgb_frame is not None and depth_frame is not None:
            if rgb_frame.shape[:2] != depth_frame.shape:
                raise ValueError("rgb and depth frame sizes differ")

        if self._height is None:
            self._height = height
            self._width = width
        elif (height, width) != (self._height, self._width):
            raise ValueError("frame size changed within a sample")

        return rgb_frame, depth_frame, state_row, quat_row, stamp

    def _fill_derivatives(self, state, timestamps):
        acceleration = state[:, 6:9]
        jerk = state[:, 9:12]
        if not (np.allclose(acceleration, 0.0)
                and np.allclose(jerk, 0.0)):
            return
        if len(timestamps) < 2 or not np.all(np.diff(timestamps) > 0):
            return

        intervals = np.diff(timestamps)
        median = float(np.median(intervals))
        breaks = np.where(intervals > 1.5 * median)[0] + 1
        starts = [0] + breaks.tolist()
        ends = breaks.tolist() + [len(timestamps)]

        for start, end in zip(starts, ends):
            if end - start < 2:
                continue
            segment_t = timestamps[start:end]
            acceleration[start:end] = np.gradient(
                state[start:end, 3:6], segment_t, axis=0, edge_order=1)
        for start, end in zip(starts, ends):
            if end - start < 2:
                continue
            segment_t = timestamps[start:end]
            jerk[start:end] = np.gradient(
                acceleration[start:end], segment_t, axis=0, edge_order=1)

    @staticmethod
    def _write_frames(path, dtype, shape, frames):
        def fill(array):
            for index, frame in enumerate(frames):
                array[index] = frame

        SampleBuffer._write_memmap(path, dtype, shape, fill)

    @staticmethod
    def _write_array(path, array):
        SampleBuffer._write_memmap(
            path, array.dtype, array.shape,
            lambda target: target.__setitem__(..., array))

    @staticmethod
    def _write_memmap(path, dtype, shape, fill):
        path = Path(path)
        tmp_path = path.with_name(path.name + ".tmp")
        array = np.lib.format.open_memmap(
            tmp_path, mode="w+", dtype=dtype, shape=shape)
        fill(array)
        array.flush()
        del array
        os.replace(tmp_path, path)
