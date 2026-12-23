"""Small runtime motion reader shared by motion streaming and evaluation.

The training repository uses a GPU-backed ``pose.MotionLib``.  Deployment only
needs interpolation of one or more retargeted PKL clips, so keeping this reader
NumPy/Torch based makes the teleoperation checkout self-contained.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml


class MotionLibrary:
    def __init__(self, motion_file: str | os.PathLike[str], device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self._clips = self._load_clips(Path(motion_file).expanduser())
        if not self._clips:
            raise ValueError(f"No valid motion clips found in {motion_file}")

    @staticmethod
    def _load_pickle(path: Path) -> dict:
        with path.open("rb") as file:
            value = pickle.load(file)
        if not isinstance(value, dict):
            raise ValueError(f"Motion file {path} must contain a dictionary")
        return value

    def _load_clips(self, path: Path) -> list[dict]:
        if path.suffix.lower() in {".yaml", ".yml"}:
            with path.open("r", encoding="utf-8") as file:
                manifest = yaml.safe_load(file) or {}
            root = Path(manifest.get("root_path", path.parent)).expanduser()
            if not root.is_absolute():
                root = (path.parent / root).resolve()
            clips = []
            for item in manifest.get("motions", []):
                clip_path = root / str(item["file"])
                clip = self._load_pickle(clip_path)
                clip["weight"] = float(item.get("weight", 1.0))
                clips.append(clip)
            return clips
        return [self._load_pickle(path)]

    @staticmethod
    def _as_array(clip: dict, key: str, shape_tail: tuple[int, ...] | None = None) -> np.ndarray:
        if key not in clip:
            raise ValueError(f"Motion clip is missing '{key}'")
        value = np.asarray(clip[key], dtype=np.float32)
        if value.ndim < 1 or (shape_tail is not None and value.shape[1:] != shape_tail):
            raise ValueError(f"Motion field '{key}' has invalid shape {value.shape}")
        return value

    def _clip_data(self, clip: dict) -> dict:
        root_pos = self._as_array(clip, "root_pos", (3,))
        root_rot = self._as_array(clip, "root_rot", (4,))
        dof_pos = self._as_array(clip, "dof_pos")
        if root_pos.shape[0] != root_rot.shape[0] or root_pos.shape[0] != dof_pos.shape[0]:
            raise ValueError("root_pos, root_rot and dof_pos must have the same frame count")
        fps = float(clip.get("fps", 50.0))
        if fps <= 0:
            raise ValueError("Motion FPS must be positive")
        dt = 1.0 / fps
        root_vel = np.gradient(root_pos, dt, axis=0).astype(np.float32)
        root_ang_vel = np.zeros_like(root_vel)
        if root_rot.shape[0] > 1:
            # Approximate angular velocity from quaternion vector differences.
            root_ang_vel[1:] = (root_rot[1:, 1:4] - root_rot[:-1, 1:4]) * (2.0 / dt)
            root_ang_vel[0] = root_ang_vel[1]
        dof_vel = np.gradient(dof_pos, dt, axis=0).astype(np.float32)
        local_body_pos = np.asarray(
            clip.get("local_body_pos", np.zeros((root_pos.shape[0], 1, 3), dtype=np.float32)),
            dtype=np.float32,
        )
        return {
            "root_pos": root_pos,
            "root_rot": root_rot,
            "root_vel": np.asarray(clip.get("root_vel", root_vel), dtype=np.float32),
            "root_ang_vel": np.asarray(clip.get("root_ang_vel", root_ang_vel), dtype=np.float32),
            "dof_pos": dof_pos,
            "dof_vel": np.asarray(clip.get("dof_vel", dof_vel), dtype=np.float32),
            "local_body_pos": local_body_pos,
            "root_pos_delta_local": np.asarray(
                clip.get("root_pos_delta_local", np.zeros_like(root_pos)), dtype=np.float32
            ),
            "dt": dt,
        }

    def _prepared(self) -> list[dict]:
        if not hasattr(self, "_prepared_clips"):
            self._prepared_clips = [self._clip_data(clip) for clip in self._clips]
        return self._prepared_clips

    def num_motions(self) -> int:
        return len(self._prepared())

    def get_motion_length(self, motion_ids: torch.Tensor | Iterable[int]) -> torch.Tensor:
        ids = torch.as_tensor(motion_ids, dtype=torch.long, device=self.device).reshape(-1)
        lengths = [max(0, clip["root_pos"].shape[0] - 1) * clip["dt"] for clip in self._prepared()]
        values = torch.as_tensor(lengths, dtype=torch.float32, device=self.device)
        return values[ids]

    def calc_motion_frame(self, motion_ids: torch.Tensor, motion_times: torch.Tensor):
        ids = torch.as_tensor(motion_ids, dtype=torch.long, device=self.device).reshape(-1)
        times = torch.as_tensor(motion_times, dtype=torch.float32, device=self.device).reshape(-1)
        if ids.numel() != times.numel():
            raise ValueError("motion_ids and motion_times must have equal lengths")
        outputs = [[] for _ in range(9)]
        for motion_id, time_value in zip(ids.tolist(), times.tolist()):
            clip = self._prepared()[int(motion_id)]
            frame = float(np.clip(time_value / clip["dt"], 0.0, clip["root_pos"].shape[0] - 1))
            lo = int(np.floor(frame))
            hi = min(lo + 1, clip["root_pos"].shape[0] - 1)
            alpha = frame - lo

            def interp(key: str) -> np.ndarray:
                return (clip[key][lo] * (1.0 - alpha) + clip[key][hi] * alpha).astype(np.float32)

            values = [
                interp("root_pos"), interp("root_rot"), interp("root_vel"),
                interp("root_ang_vel"), interp("dof_pos"), interp("dof_vel"),
                interp("local_body_pos"), interp("root_pos_delta_local"),
            ]
            for index, value in enumerate(values):
                outputs[index].append(value)
        tensors = [torch.as_tensor(np.stack(values), device=self.device) for values in outputs]
        return (*tensors,)


MotionLib = MotionLibrary
