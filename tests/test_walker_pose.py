"""Exercise the simulation publisher without opening a Redis or headset connection."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from deployment.configuration import default_config_path, load_yaml_config
from deployment.scripts.xrobot_teleop_to_sim import XRobotTeleopToSim


def publisher(robot="walker", enabled=True):
    config = load_yaml_config(default_config_path("robot/walker/teleop_supermimic.yaml"))
    config["robot"] = robot
    if not enabled:
        del config["publish_gmr_pose"]
    pub = XRobotTeleopToSim(SimpleNamespace(**config))
    pub.redis_pipeline = Mock()
    return pub


class WalkerPoseTest(unittest.TestCase):
    def setUp(self):
        self.pub = publisher()
        self.qpos = np.zeros(37)
        self.qpos[:3] = [4.0, -1.5, 0.9]
        self.qpos[3:7] = [np.cos(0.6), 0, 0, np.sin(0.6)]
        self.obs = self.pub.default_mimic_obs.copy()
        self.obs[[0, 5]] = [0.31, -0.4]

    def publish(self, state, *, blend=False, tracked=True):
        pub = self.pub
        pub.state_machine.state = state
        pipe = pub.redis_pipeline
        pipe.reset_mock()
        pub.publish_mimic_obs(self.obs, interpolating=blend, gmr_qpos=self.qpos if tracked else None)
        pipe.execute.assert_called_once_with()
        self.assertEqual(pipe.method_calls[-1][0], "execute")
        data = {call.args[0]: call.args[1] for call in pipe.set.call_args_list}
        np.testing.assert_array_equal(json.loads(data["action_body_walker"]), self.obs)
        self.assertEqual(len(self.obs), 36)
        if pub.skeleton is not None:
            self.assertEqual(json.loads(data["pico_frame_walker"]), [5, 6, data["t_action"]])
        else:
            self.assertNotIn("pico_frame_walker", data)
        if "gmr_pose_walker" not in data:
            pipe.delete.assert_called_once_with("gmr_pose_walker")
            return None
        raw = data["gmr_pose_walker"]
        pipe.set.assert_any_call("gmr_pose_walker", raw, ex=2)
        stamp, *pose = json.loads(raw)
        self.assertEqual(stamp, data["t_action"])
        return pose

    def test_segment_hold_resume_and_tracking_loss(self):
        self.assertIsNone(self.publish("idle"))
        self.assertIsNone(self.publish("teleop", blend=True))
        first, *pose = self.publish("teleop")
        np.testing.assert_allclose(pose, [4.0, -1.5, 1.2])
        self.assertEqual(self.publish("teleop")[0], first)
        self.qpos[0] = 20
        self.assertEqual(self.publish("pause"), ["hold"])
        self.assertIsNone(self.publish("teleop", blend=True))
        second, *pose = self.publish("teleop")
        self.assertNotEqual(first, second)
        self.assertEqual(pose[0], 20)
        self.assertIsNone(self.publish("teleop", tracked=False))
        self.assertNotEqual(self.publish("teleop")[0], second)
        self.assertIsNone(self.publish("exit"))

    def test_recording_shares_the_action_transaction(self):
        self.pub.skeleton = Mock()
        self.pub.skeleton.next_marker.side_effect = lambda t: json.dumps([5, 6, t])
        self.assertIsNotNone(self.publish("teleop"))
        self.pub.skeleton.record.assert_called_once()

    def test_other_publishers_leave_pose_key_alone(self):
        for pub in (publisher(enabled=False), publisher("unitree_g1"), publisher("tienkung")):
            pub.state_machine.state = "teleop"
            pub.publish_mimic_obs(pub.default_mimic_obs, gmr_qpos=self.qpos)
            self.assertFalse(pub.publish_gmr_pose)
            self.assertNotIn(
                "gmr_pose_walker", [call.args[0] for call in pub.redis_pipeline.set.call_args_list]
            )
            pub.redis_pipeline.delete.assert_not_called()
