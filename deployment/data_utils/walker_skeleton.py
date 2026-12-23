"""Local PICO capture, indexed by the Walker publisher's action sequence."""

import json
import os
import time
from pathlib import Path

import numpy as np


# One row per publication, including default, held and interpolated actions.
_FRAME = np.dtype(
    [
        ("capture_time_ns", "i8"),
        ("body_timestamp_ns", "i8"),
        ("body_valid", "?"),
        ("sdk_time_consistent", "?"),
        ("joint_timestamp", "i8", (24,)),
        ("raw_pose_xyzw", "f8", (24, 7)),
        ("raw_velocity", "f8", (24, 6)),
        ("raw_acceleration", "f8", (24, 6)),
        ("human_pose_wxyz", "f8", (24, 7)),
        ("gmr_qpos", "f8", (37,)),
        ("retarget_obs", "f4", (36,)),
        ("published_obs", "f4", (36,)),
        ("state", "U6"),
        ("interpolating", "?"),
        ("t_action_ms", "i8"),
    ]
)


class WalkerSkeletonRecorder:
    def __init__(
        self, directory, body_names, joint_names, height, fps, *,
        walker_gmr=False, retarget_backend="gmr", robokit_device="", robokit_hold_feet=False,
    ):
        self.session_id = time.time_ns()
        folder = Path(directory).expanduser().resolve()
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / f"{self.session_id}.npz"
        self.body_names = tuple(body_names)
        self.joint_names = tuple(joint_names)
        self.height = height
        self.fps = fps
        self.walker_gmr = walker_gmr
        self.retarget_backend = retarget_backend
        self.robokit_device = robokit_device
        self.robokit_hold_feet = robokit_hold_feet
        # A flat buffer allows a zero-copy NumPy view at shutdown.
        self._frames = bytearray()

    def capture(self, raw, human, timestamp_before):
        """Copy the SDK sample and converted IK input before GMR mutates it."""
        row = np.zeros((), dtype=_FRAME)
        row["capture_time_ns"] = time.time_ns()
        row["body_timestamp_ns"] = -1
        row["joint_timestamp"] = -1
        for field in (
            "raw_pose_xyzw",
            "raw_velocity",
            "raw_acceleration",
            "human_pose_wxyz",
            "gmr_qpos",
            "retarget_obs",
        ):
            row[field] = np.nan
        if human is not None:
            poses, velocities, accelerations, timestamps, body_time = raw
            row["body_valid"] = True
            # The SDK exposes separate getters, each with its own mutex.
            row["sdk_time_consistent"] = timestamp_before == body_time
            row["body_timestamp_ns"] = body_time
            row["joint_timestamp"] = timestamps
            row["raw_pose_xyzw"] = poses
            row["raw_velocity"] = velocities
            row["raw_acceleration"] = accelerations
            row["human_pose_wxyz"] = [[*human[name][0], *human[name][1]] for name in self.body_names]
        return row

    def next_marker(self, stamp_ms):
        index = len(self._frames) // _FRAME.itemsize
        return json.dumps([self.session_id, index, stamp_ms])

    def record(self, row, state, interpolating, published, stamp_ms):
        """Append the row only after the Redis transaction succeeded."""
        if row is None:
            # Initial default and exit interpolation have no new IK input.
            row = self.capture(None, None, None)
        row["state"] = state
        row["interpolating"] = interpolating
        row["published_obs"] = published
        row["t_action_ms"] = stamp_ms
        self._frames.extend(row.tobytes())

    def save(self):
        if not self._frames:
            return
        data = np.frombuffer(self._frames, dtype=_FRAME)
        # Keep body data private even when DIR is an existing shared directory.
        with open(self.path, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            np.savez_compressed(
                stream,
                session_id=self.session_id,
                frame_id=np.arange(len(data)),
                body_joint_names=self.body_names,
                robot_joint_names=self.joint_names,
                actual_human_height=self.height,
                target_fps=self.fps,
                walker_gmr=self.walker_gmr,
                retarget_backend=self.retarget_backend,
                robokit_device=self.robokit_device,
                robokit_hold_feet=self.robokit_hold_feet,
                **{name: data[name] for name in _FRAME.names},
            )
        print(f"Saved {len(data)} Walker PICO frames to {self.path}", flush=True)
