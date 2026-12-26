import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from deployment.configuration import default_config_path, load_yaml_config
from deployment.scripts import xrobot_teleop_to_real as real_pub
from deployment.scripts import xrobot_teleop_to_sim as sim_pub


def _make_sim_args(**overrides):
    config = load_yaml_config(default_config_path("robot/walker/teleop_sim.yaml"))
    config.update(overrides)
    return SimpleNamespace(**config)


def _make_real_args(**overrides):
    config = load_yaml_config(default_config_path("robot/tienkung/teleop_real.yaml"))
    config.update(overrides)
    return SimpleNamespace(**config)


class TeleopFilterAndPreviewTest(unittest.TestCase):
    def test_sim_filter_lowpass_and_quaternion_sign_alignment(self):
        pub = sim_pub.XRobotTeleopToSim(_make_sim_args(qpos_lowpass_alpha=0.5))
        q0 = np.zeros(7 + pub.robot_spec.num_actions, dtype=np.float32)
        q0[3] = 1.0
        np.testing.assert_allclose(pub.filter_qpos(q0), q0)

        # Negated quaternion represents the exact same orientation and must not jump.
        q1 = q0.copy()
        q1[0] = 2.0
        q1[3] = -1.0
        filtered = pub.filter_qpos(q1)
        self.assertAlmostEqual(float(filtered[0]), 1.0, places=6)
        np.testing.assert_allclose(filtered[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_real_filter_lowpass_and_quaternion_sign_alignment(self):
        pub = real_pub.XRobotTeleopToReal(_make_real_args(qpos_lowpass_alpha=0.25))
        q0 = np.zeros(7 + pub.robot_spec.num_actions, dtype=np.float32)
        q0[3] = 1.0
        np.testing.assert_allclose(pub.filter_qpos(q0), q0)

        q1 = q0.copy()
        q1[7] = 4.0
        q1[3] = -1.0
        filtered = pub.filter_qpos(q1)
        self.assertAlmostEqual(float(filtered[7]), 1.0, places=6)
        np.testing.assert_allclose(filtered[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_invalid_lowpass_alpha_rejected(self):
        for alpha in (0.0, -0.1, 1.1):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    sim_pub.XRobotTeleopToSim(_make_sim_args(qpos_lowpass_alpha=alpha))
                with self.assertRaises(ValueError):
                    real_pub.XRobotTeleopToReal(_make_real_args(qpos_lowpass_alpha=alpha))

    def test_sim_preview_passes_filtered_qpos_and_human_data(self):
        args = _make_sim_args(preview=True, preview_show_human=True, preview_show_human_body_name=True)
        pub = sim_pub.XRobotTeleopToSim(args)
        pub.viewer = MagicMock()
        qpos = np.zeros(7 + pub.robot_spec.num_actions, dtype=np.float32)
        qpos[3] = 1.0
        human = {"Pelvis": (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))}
        pub.last_preview_qpos = qpos
        pub.last_preview_human_data = human

        pub.preview_step()
        pub.viewer.step.assert_called_once()
        kwargs = pub.viewer.step.call_args.kwargs
        np.testing.assert_array_equal(kwargs["root_pos"], qpos[:3])
        np.testing.assert_array_equal(kwargs["root_rot"], qpos[3:7])
        np.testing.assert_array_equal(kwargs["dof_pos"], qpos[7:])
        self.assertIs(kwargs["human_motion_data"], human)
        self.assertTrue(kwargs["show_human_body_name"])

        pub.args.preview_show_human = False
        pub.preview_step()
        self.assertIsNone(pub.viewer.step.call_args.kwargs["human_motion_data"])

    def test_cli_overrides_parse_for_sim_and_real(self):
        with patch.object(
            sys,
            "argv",
            [
                "xrobot_teleop_to_sim.py",
                "--config",
                default_config_path("robot/walker/teleop_sim.yaml"),
                "--qpos_lowpass_alpha",
                "0.5",
                "--preview",
                "--no-preview_show_human",
                "--preview_show_human_body_name",
            ],
        ):
            args = sim_pub.parse_args()
        self.assertAlmostEqual(args.qpos_lowpass_alpha, 0.5)
        self.assertTrue(args.preview)
        self.assertFalse(args.preview_show_human)
        self.assertTrue(args.preview_show_human_body_name)

        with patch.object(
            sys,
            "argv",
            [
                "xrobot_teleop_to_sim.py",
                "--config",
                default_config_path("robot/walker/teleop_supermimic.yaml"),
                "--actual_human_height",
                "1.72",
                "--redis-ip",
                "localhost",
                "--redis-port",
                "6380",
                "--redis-db",
                "0",
                "--target_fps",
                "60",
                "--no-publish-gmr-pose",
            ],
        ):
            args = sim_pub.parse_args()
        self.assertAlmostEqual(args.actual_human_height, 1.72)
        self.assertEqual(args.redis_ip, "localhost")
        self.assertEqual(args.redis_port, 6380)
        self.assertEqual(args.redis_db, 0)
        self.assertEqual(args.target_fps, 60)
        self.assertFalse(args.publish_gmr_pose)

        with patch.object(
            sys,
            "argv",
            [
                "xrobot_teleop_to_real.py",
                "--config",
                default_config_path("robot/tienkung/teleop_real.yaml"),
                "--qpos_lowpass_alpha",
                "0.6",
            ],
        ):
            args = real_pub.parse_args()
        self.assertAlmostEqual(args.qpos_lowpass_alpha, 0.6)


if __name__ == "__main__":
    unittest.main()
