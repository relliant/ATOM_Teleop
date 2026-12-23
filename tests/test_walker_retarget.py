"""Walker simulation GMR tests. No headset or Redis server is needed."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from deployment.configuration import default_config_path
from deployment.data_utils.walker_retarget import WalkerRetarget
from deployment.scripts import xrobot_teleop_to_sim as publisher
from general_motion_retargeting.params import ROBOT_XML_DICT


def args_for(config, *options):
    with patch.object(sys, "argv", ["test", "--config", default_config_path("robot/" + config), *options]):
        return publisher.parse_args()


def body(span=0.8, gap=0.0):
    human = {"Pelvis": [[2.0, -0.2, span + 0.08], [1, 0, 0, 0]]}
    for side, y, z in (("Left", 0.1, 0.08), ("Right", -0.1, 0.08 + gap)):
        human[side + "_Ankle"] = [[2.0, y, z], [0, 1, 0, 0]]
        human[side + "_Foot"] = [[2.11, y, z - 0.05], [1, 0, 0, 0]]
    return human


class WalkerRetargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT["walker"]))

    def setUp(self):
        self.offsets = {name: np.array([0, 0, 0.05]) for name in ("Left_Foot", "Right_Foot", "Pelvis")}
        self.q = self.model.qpos0.copy()
        self.q[:3] = [1.75, 0, 1.0]
        self.q[7:] = publisher.DEFAULT_MIMIC_OBS["walker"][6:]
        self.ik = SimpleNamespace(model=self.model, pos_offsets1=self.offsets, retarget=Mock())
        self.ik.retarget.side_effect = lambda *a, **kw: self.q.copy()
        self.adapter = WalkerRetarget(self.ik, 1.65)

    def test_ankle_xyz_and_foot_rotation_without_mutating_input_or_ik(self):
        human = body()
        original = self.q.copy()

        def solve(targets, offset_to_ground):
            self.assertTrue(offset_to_ground)
            for side in ("Left", "Right"):
                key = side + "_Foot"
                np.testing.assert_equal(targets[key][0], human[side + "_Ankle"][0])
                np.testing.assert_equal(targets[key][1], human[key][1])
                np.testing.assert_array_equal(self.ik.pos_offsets1[key], 0)
            self.assertIs(self.ik.pos_offsets1["Pelvis"], self.offsets["Pelvis"])
            targets.clear()
            return self.q.copy()

        self.ik.retarget.side_effect = solve
        qpos = self.adapter.retarget(human)
        self.assertEqual(human, body())
        self.assertIs(self.ik.pos_offsets1, self.offsets)
        np.testing.assert_array_equal(self.q, original)
        np.testing.assert_array_equal(qpos[:2], human["Pelvis"][0][:2])
        np.testing.assert_array_equal(qpos[19:], original[19:])
        self.assertAlmostEqual(self.adapter.sole_height(qpos), 0.0, places=9)

    def test_restore_offsets_after_solver_error(self):
        self.ik.retarget.side_effect = RuntimeError("IK failure")
        with self.assertRaisesRegex(RuntimeError, "IK failure"):
            self.adapter.retarget(body())
        self.assertIs(self.ik.pos_offsets1, self.offsets)

    def test_no_ankle_history_uses_both_original_foot_targets(self):
        for bad in (None, [0, 0, 0], [np.nan, 0, 0], [0, 0], [10, 10, 1], [2.11, -0.1, 0.03]):
            human = body()
            if bad is None:
                del human["Right_Ankle"]
            else:
                human["Right_Ankle"][0] = bad
            qpos = self.adapter.retarget(human)
            targets = self.ik.retarget.call_args.args[0]
            for key in ("Left_Foot", "Right_Foot"):
                self.assertEqual(targets[key], human[key])
            np.testing.assert_equal(qpos[:2], human["Pelvis"][0][:2])
            self.assertAlmostEqual(self.adapter.sole_height(qpos), 0)

    def test_missing_sample_uses_last_offset_in_the_rotating_foot_frame(self):
        human = body()
        self.adapter.retarget(human)
        del human["Left_Ankle"]
        human["Left_Foot"] = [
            [2.0, 0.21, 0.03],
            Rotation.from_euler("z", np.pi / 2).as_quat(scalar_first=True),
        ]
        self.adapter.retarget(human)
        targets = self.ik.retarget.call_args.args[0]
        np.testing.assert_allclose(targets["Left_Foot"][0], [2, 0.1, 0.08])
        np.testing.assert_allclose(targets["Right_Foot"][0], [2, -0.1, 0.08])

    def test_tilted_cylinder_support_matches_sampled_rims(self):
        adapter = self.adapter
        self.assertEqual(len(adapter.cylinders), 4)
        np.testing.assert_equal(adapter.indices, np.arange(7, 19).reshape(2, 6))
        self.q[7:19] = 0
        level = adapter.sole_height(self.q)
        self.assertAlmostEqual(level - adapter.fk.body("ankle_roll_l_link").xpos[2], -0.057, places=6)
        angle = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
        for roll, pitch in ((0.3, -0.6), (-0.4, 0.2), (0.0, -1.2)):
            self.q[11:13] = [pitch, roll]
            value = adapter.sole_height(self.q)
            samples = []
            for index in adapter.cylinders:
                r, h = self.model.geom_size[index, :2]
                geom = adapter.fk.geom(index)
                for cap in (-h, h):
                    rim = np.stack([r * np.cos(angle), r * np.sin(angle), np.full_like(angle, cap)])
                    samples.append(geom.xpos[2] + (geom.xmat.reshape(3, 3) @ rim)[2].min())
            self.assertAlmostEqual(value, min(samples), places=7)

    def test_spread_fades_without_overwriting_swing(self):
        for gap, delta in ((0, 0.04), (0.03, 0.02), (0.05, 0)):
            qpos = self.adapter.retarget(body(gap=gap))
            expected = self.q.copy()
            expected[[7, 12, 13, 18]] += [delta, -delta, -delta, delta]
            np.testing.assert_allclose(qpos[3:], expected[3:], atol=1e-12)

    def test_deep_crouch_preserves_heading_and_upper_body_with_feet_grounded(self):
        self.q[2] = 0.32
        self.q[3:7] = Rotation.from_euler("xyz", [0.4, 0.5, -2.9]).as_quat(scalar_first=True)
        self.q[[10, 16]] = 2.39
        self.q[7] = 0.78
        qpos = self.adapter.retarget(body(span=0.35))
        angles = Rotation.from_quat(qpos[3:7], scalar_first=True).as_euler("xyz")
        np.testing.assert_allclose(angles, [0.06, 0.075, -2.9])
        np.testing.assert_array_equal(qpos[19:], self.q[19:])
        self.assertTrue((qpos[[10, 16]] < 2.2).all())
        self.assertAlmostEqual(self.adapter.sole_height(qpos), 0.0, places=9)
        self.assertGreater(qpos[2] - self.q[2], 0.1)
        self.q[7] = self.model.joint("hip_roll_l_joint").range[1]
        for span in (0.35, 0.40, 0.66, 0.68, 0.8):
            qpos = self.adapter.retarget(body(span=span))
            legs = qpos[self.adapter.indices]
            self.assertTrue((legs >= self.adapter.limits[..., 0]).all())
            self.assertTrue((legs <= self.adapter.limits[..., 1]).all())
            near = self.adapter.retarget(body(span=span + 1e-7))
            np.testing.assert_allclose(qpos, near, atol=1e-5)

    def test_cli_defaults_and_overrides(self):
        config = "walker/teleop_supermimic.yaml"
        self.assertTrue(args_for(config).walker_gmr)
        self.assertFalse(args_for(config, "--no-walker-gmr").walker_gmr)
        self.assertTrue(args_for("walker/teleop_sim.yaml", "--walker-gmr").walker_gmr)
        for other in ("walker/teleop_sim.yaml", "tienkung/teleop_sim.yaml", "g1/teleop.yaml"):
            self.assertFalse(args_for(other).walker_gmr)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            args_for("g1/teleop.yaml", "--walker-gmr")

    def start_publisher(self, *options):
        args = args_for("walker/teleop_supermimic.yaml", *options)
        args.wait_for_xrobot_data = False
        pub = publisher.XRobotTeleopToSim(args)
        self.ik.configuration = SimpleNamespace(data=SimpleNamespace(qpos=self.q))
        with (
            patch.object(publisher, "XRobotStreamer"),
            patch.object(publisher, "GMR", return_value=self.ik),
            patch.object(publisher.redis, "Redis"),
            patch.object(publisher, "print"),
        ):
            pub.initialize()
        return pub

    def test_publisher_uses_one_result_for_packet_and_pose(self):
        pub = self.start_publisher("--actual-human-height", "1.65")
        self.assertIsInstance(pub.walker_retarget, WalkerRetarget)
        self.assertEqual(pub.walker_retarget.human_height, 1.65)
        self.assertIsNone(pub.get_retarget_obs(None))
        np.testing.assert_array_equal(pub.get_retarget_obs(body()), pub.default_mimic_obs)
        obs = pub.get_retarget_obs(body())
        self.assertEqual(obs.shape, (36,))
        np.testing.assert_equal(obs[6:], pub.last_qpos[7:].astype(np.float32))
        self.assertEqual(obs[2], np.float32(pub.last_qpos[2]))
        np.testing.assert_equal(pub.last_qpos[:2], body()["Pelvis"][0][:2])

    def test_disabled_publisher_uses_unmodified_gmr(self):
        pub = self.start_publisher("--no-walker-gmr")
        self.assertIsNone(pub.walker_retarget)
        human = body()
        pub.get_retarget_obs(human)
        self.ik.retarget.assert_called_with(human, offset_to_ground=True)
        np.testing.assert_equal(pub.last_qpos, self.q)
