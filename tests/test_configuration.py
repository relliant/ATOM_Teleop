import argparse
import sys
import unittest
from unittest.mock import patch

import numpy as np

from deployment.configuration import configured_parser, default_config_path, load_yaml_config
from deployment.data_utils.params import DEFAULT_HAND_POSE, DEFAULT_MIMIC_OBS
from deployment.robot_control.config import Config
from deployment.robot_specs import ROBOT_SPECS


class ConfigurationTest(unittest.TestCase):
    def test_runtime_config_preserves_selected_cli_overrides(self):
        with patch.object(sys, "argv", ["test", "--record_proprio"]):
            parser = configured_parser("test", default_config_path("robot/g1/sim.yaml"))
            parser.add_argument(
                "--record_proprio", action=argparse.BooleanOptionalAction
            )
            args = parser.parse_args()

        self.assertTrue(args.record_proprio)
        self.assertEqual(args.redis_port, 6379)
        self.assertEqual(args.xml, "assets/g1/g1_sim2sim_29dof.xml")

    def test_robot_array_dimensions_match_num_actions(self):
        for spec in ROBOT_SPECS.values():
            for field in (
                "default_dof_pos",
                "action_scale",
                "stiffness",
                "damping",
                "torque_limits",
            ):
                self.assertEqual(getattr(spec, field).shape, (spec.num_actions,))
            self.assertEqual(spec.mujoco_default_qpos.shape, (spec.num_actions + 7,))

    def test_teleop_defaults_match_robot_observation_dimensions(self):
        for robot in ("unitree_g1", "tienkung", "walker"):
            self.assertEqual(
                DEFAULT_MIMIC_OBS[robot].shape,
                (ROBOT_SPECS[robot].n_mimic_obs,),
            )
        for sides in DEFAULT_HAND_POSE.values():
            for poses in sides.values():
                for values in poses.values():
                    self.assertEqual(values.dtype, np.float32)

    def test_g1_control_config_keeps_button_names_as_strings(self):
        config = Config(default_config_path("../robot_control/configs/g1.yaml"))
        self.assertEqual(config.controller_mapping["Y"], 0x0800)
        recorder = load_yaml_config(default_config_path("robot/walker/record_vla.yaml"))
        self.assertEqual(recorder["record_stop_button"], "Y")

    def test_walker_pico_config_matches_full_body_runtime(self):
        config = load_yaml_config(default_config_path("robot/walker/teleop_sim.yaml"))
        spec = ROBOT_SPECS[config["robot"]]
        self.assertEqual(config["robot"], "walker")
        self.assertEqual(config["target_fps"], spec.policy_frequency_hz)
        self.assertEqual(config["redis_port"], 6379)
        self.assertEqual(spec.ros_topics["action_body"], "action_body_walker")
        self.assertEqual(DEFAULT_MIMIC_OBS["walker"].shape, (36,))

    def test_supermimic_walker_publisher_uses_separate_sim_database(self):
        config = load_yaml_config(default_config_path("robot/walker/teleop_supermimic.yaml"))
        atom = load_yaml_config(default_config_path("robot/walker/teleop_sim.yaml"))
        self.assertTrue(config["publish_gmr_pose"])
        self.assertTrue(config["walker_gmr"])
        self.assertEqual(config["walker_retarget_backend"], "gmr")
        self.assertEqual(config.keys() - {"publish_gmr_pose", "walker_gmr", "walker_retarget_backend"}, atom.keys())
        self.assertEqual(config["robot"], "walker")
        self.assertEqual(config["target_fps"], 50)
        self.assertEqual(config["redis_ip"], "127.0.0.1")
        self.assertEqual(config["redis_port"], 6379)
        self.assertEqual(config["redis_db"], 15)
        self.assertEqual(atom["redis_db"], 0)
        self.assertTrue(config["wait_for_xrobot_data"])
        self.assertFalse(config["start_xrobot_service"])

    def test_all_deployment_configs_are_mappings(self):
        for file_name in (
            "robot/g1/real.yaml",
            "robot/g1/sim.yaml",
            "robot/g1/teleop.yaml",
            "shared/robots.yaml",
            "shared/teleop_defaults.yaml",
            "robot/tienkung/sim.yaml",
            "robot/tienkung/teleop_real.yaml",
            "robot/tienkung/teleop_sim.yaml",
            "tools/diagnose_xrobot.yaml",
            "tools/preview_retarget.yaml",
            "robot/walker/control.yaml",
            "robot/walker/record_vla.yaml",
            "robot/walker/sim.yaml",
            "robot/walker/teleop_arms.yaml",
            "robot/walker/teleop_sim.yaml",
        ):
            self.assertIsInstance(load_yaml_config(default_config_path(file_name)), dict)


if __name__ == "__main__":
    unittest.main()
