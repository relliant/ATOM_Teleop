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


if __name__ == "__main__":
    unittest.main()
