import json
import tempfile
import unittest

import numpy as np

from deployment.data_utils.walker_skeleton import WalkerSkeletonRecorder
from deployment.robot_specs import get_robot_spec


class WalkerSkeletonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.names = [f"body_{i}" for i in range(24)]
        self.joints = get_robot_spec("walker").joint_order_policy
        self.recorder = WalkerSkeletonRecorder(directory.name, self.names, self.joints, 1.72, 50)

    def test_copies_sdk_and_ik_input_before_retargeting(self):
        recorder = self.recorder
        body_time = 1234567890123456789
        pose = np.arange(24 * 7).reshape(24, 7) + 0.25
        velocity = np.arange(24 * 6).reshape(24, 6) + 0.5
        acceleration = -velocity
        timestamps = body_time + np.arange(24)
        raw = (pose.copy(), velocity, acceleration, timestamps, body_time)
        converted = pose[:, [0, 2, 1, 6, 3, 4, 5]].copy()
        human = {name: [p[:3].tolist(), p[3:].tolist()] for name, p in zip(self.names, converted)}
        row = recorder.capture(raw, human, body_time)
        raw[0][:] = 0
        human[self.names[0]][0][1] = -10
        human.clear()
        qpos = np.linspace(-1, 1, 37)
        obs = np.linspace(-1, 1, 36, dtype=np.float32)
        row["gmr_qpos"] = qpos
        row["retarget_obs"] = obs
        # During pause the published command can differ from the live IK output.
        held = np.zeros(36, dtype=np.float32)
        recorder.record(row, "pause", False, held, 1000)
        held[:] = 1
        recorder.save()
        with np.load(recorder.path, allow_pickle=False) as data:
            self.assertEqual(int(data["session_id"]), recorder.session_id)
            self.assertEqual(data["body_joint_names"].tolist(), self.names)
            self.assertEqual(data["robot_joint_names"].tolist(), self.joints)
            self.assertEqual(float(data["actual_human_height"]), 1.72)
            self.assertEqual(int(data["target_fps"]), 50)
            self.assertFalse(data["walker_gmr"])
            self.assertTrue(data["sdk_time_consistent"][0])
            self.assertEqual(data["body_timestamp_ns"][0], body_time)
            np.testing.assert_array_equal(data["joint_timestamp"][0], timestamps)
            np.testing.assert_array_equal(data["raw_pose_xyzw"][0], pose)
            np.testing.assert_array_equal(data["raw_velocity"][0], velocity)
            np.testing.assert_array_equal(data["raw_acceleration"][0], acceleration)
            np.testing.assert_array_equal(data["human_pose_wxyz"][0], converted)
            np.testing.assert_array_equal(data["gmr_qpos"][0], qpos)
            np.testing.assert_array_equal(data["retarget_obs"][0], obs)
            np.testing.assert_array_equal(data["published_obs"][0], 0)

    def test_marker_follows_publications_including_missing_or_split_samples(self):
        recorder = self.recorder
        pose = np.ones((24, 7))
        motion = np.ones((24, 6))
        raw = (pose, motion, motion, np.arange(24), 501)
        human = {name: [p[:3], p[3:]] for name, p in zip(self.names, pose)}
        split = recorder.capture(raw, human, 500)
        missing = recorder.capture((None,) * 5, None, 501)
        states = ["idle", "teleop", "pause", "exit"]
        for i, row in enumerate([None, split, missing, None]):
            stamp = 1000 + 20 * i
            marker = json.loads(recorder.next_marker(stamp))
            self.assertEqual(marker, [recorder.session_id, i, stamp])
            recorder.record(row, states[i], i % 2 == 1, np.full(36, i), stamp)
        recorder.save()
        with np.load(recorder.path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["frame_id"], np.arange(4))
            np.testing.assert_array_equal(data["t_action_ms"], [1000, 1020, 1040, 1060])
            np.testing.assert_array_equal(data["state"], states)
            np.testing.assert_array_equal(data["interpolating"], [False, True, False, True])
            np.testing.assert_array_equal(data["body_valid"], [False, True, False, False])
            np.testing.assert_array_equal(data["body_timestamp_ns"], [-1, 501, -1, -1])
            self.assertFalse(data["sdk_time_consistent"].any())
            missing = ~data["body_valid"]
            np.testing.assert_array_equal(data["joint_timestamp"][missing], -1)
            for field in (
                "raw_pose_xyzw",
                "raw_velocity",
                "raw_acceleration",
                "human_pose_wxyz",
                "gmr_qpos",
                "retarget_obs",
            ):
                self.assertTrue(np.isnan(data[field][missing]).all(), field)
            np.testing.assert_array_equal(data["published_obs"][:, 0], np.arange(4))

    def test_empty_unconfirmed_session_and_private_exclusive_file(self):
        recorder = self.recorder
        recorder.next_marker(1000)
        recorder.save()
        self.assertFalse(recorder.path.exists())
        recorder.record(None, "idle", False, np.zeros(36), 1001)
        recorder.save()
        self.assertEqual(recorder.path.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            recorder.save()
