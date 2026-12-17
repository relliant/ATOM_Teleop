import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from deployment.configuration import default_config_path, load_yaml_config
from deployment.robot_specs import get_robot_spec


REPO_ROOT = Path(__file__).resolve().parents[1]


class WalkerPicoTest(unittest.TestCase):
    def test_walker_retarget_model_contains_policy_joints_and_ik_bodies(self):
        model_path = (
            REPO_ROOT
            / "data_processing/assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml"
        )
        model = ET.parse(model_path).getroot()
        joint_names = {joint.get("name") for joint in model.iter("joint")}
        body_names = {body.get("name") for body in model.iter("body")}
        actuator_names = {
            actuator.get("name")
            for actuator_group in model.iter("actuator")
            for actuator in actuator_group
        }
        floor_geoms = [
            geom
            for geom in model.iter("geom")
            if geom.get("type") == "plane"
        ]

        spec = get_robot_spec("walker")
        self.assertEqual(set(spec.joint_order_policy) - joint_names, set())
        self.assertEqual(set(spec.joint_order_policy) - actuator_names, set())
        self.assertTrue(floor_geoms)

        ik_path = (
            REPO_ROOT
            / "data_processing/general_motion_retargeting/ik_configs/xrobot_to_walker.json"
        )
        with ik_path.open("r", encoding="utf-8") as ik_file:
            ik_config = json.load(ik_file)
        ik_bodies = set(ik_config["ik_match_table1"]) | set(
            ik_config["ik_match_table2"]
        )
        self.assertEqual(ik_bodies - body_names, set())

    def test_walker_publisher_and_policy_server_share_redis(self):
        teleop = load_yaml_config(default_config_path("robot/walker/teleop_sim.yaml"))
        sim = load_yaml_config(default_config_path("robot/walker/sim.yaml"))
        for field in ("redis_ip", "redis_port", "redis_db"):
            self.assertEqual(teleop[field], sim[field])

    def test_walker_sim_models_keep_policy_armature_parameters(self):
        model_paths = (
            REPO_ROOT / "assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml",
            REPO_ROOT
            / "data_processing/assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml",
        )
        expected_armature = {
            "hip_roll_l_joint": 0.0103,
            "hip_pitch_l_joint": 0.0251,
            "hip_yaw_l_joint": 0.0103,
            "knee_pitch_l_joint": 0.0251,
            "hip_roll_r_joint": 0.0103,
            "hip_pitch_r_joint": 0.0251,
            "hip_yaw_r_joint": 0.0103,
            "knee_pitch_r_joint": 0.0251,
            "waist_yaw_joint": 0.0103,
        }
        expected_armature.update(
            {
                joint_name: 0.003597
                for joint_name in (
                    "ankle_pitch_l_joint",
                    "ankle_roll_l_joint",
                    "ankle_pitch_r_joint",
                    "ankle_roll_r_joint",
                    "head_yaw_joint",
                    "head_pitch_joint",
                    "head_roll_joint",
                    "shoulder_pitch_l_joint",
                    "shoulder_roll_l_joint",
                    "shoulder_yaw_l_joint",
                    "elbow_pitch_l_joint",
                    "elbow_yaw_l_joint",
                    "wrist_pitch_l_joint",
                    "wrist_roll_l_joint",
                    "shoulder_pitch_r_joint",
                    "shoulder_roll_r_joint",
                    "shoulder_yaw_r_joint",
                    "elbow_pitch_r_joint",
                    "elbow_yaw_r_joint",
                    "wrist_pitch_r_joint",
                    "wrist_roll_r_joint",
                )
            }
        )

        for model_path in model_paths:
            model = ET.parse(model_path).getroot()
            armature = {
                joint.get("name"): float(joint.get("armature"))
                for joint in model.iter("joint")
                if joint.get("armature") is not None
            }
            self.assertEqual(armature, expected_armature)


if __name__ == "__main__":
    unittest.main()
