"""Exercise the Walker simulation backend without an XR session or Redis connection."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.configuration import default_config_path
from deployment.data_utils import walker_robokit as rk
from deployment.robot_specs import get_robot_spec
from deployment.scripts import xrobot_teleop_to_sim as publisher


JOINTS = get_robot_spec("walker").joint_order_policy
CONFIG = default_config_path("robot/walker/teleop_supermimic.yaml")
BACKEND = ["--walker-retarget-backend", "robokit"]


def arguments(*options, config=CONFIG):
    with patch.object(sys, "argv", ["test", "--config", config, *options]):
        return publisher.parse_args()


def skeleton(span=0.81, lift=0.0, yaw=0.0):
    heading = Rotation.from_euler("z", yaw)
    root = np.array([1.2, -2.4, -1.4 + span])
    neutral = [0.5, 0.5, -0.5, -0.5]
    human = {}

    def put(key, offset, quat=neutral):
        q = (heading * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
        human[key] = [(root + heading.apply(offset)).tolist(), q.tolist()]

    put("Pelvis", [0, 0, 0])
    put("Spine3", [0, 0, 0.29])
    put("Head", [0, 0, 0.55])
    for side, sign in (("Left", 1), ("Right", -1)):
        dz = lift if side == "Left" else 0.0
        put(side + "_Hip", [0, sign * 0.06, -0.08])
        put(side + "_Knee", [0.03, sign * 0.12, -span / 2])
        put(side + "_Ankle", [0, sign * 0.12, dz - span], [1, 0, 0, 0])
        put(side + "_Foot", [0.105, sign * 0.155, dz - span - 0.05])
        arm = [1, 0, -1, 0] if sign > 0 else [0, 1, 0, -1]
        put(side + "_Shoulder", [0, sign * 0.2, 0.39], arm)
        put(side + "_Elbow", [0, sign * 0.25, 0.14], arm)
        put(side + "_Wrist", [0.12, sign * 0.27, -0.10], arm)
    return human


def solver():
    names = ("Right_Foot", "Pelvis", "Left_Foot", "Head")
    obj = Mock(human_joint_names=names)
    obj.robot.spec = SimpleNamespace(
        base_link_name="pelvis", actuated_joint_names=list(JOINTS), actuated_joint_velocity_limits=np.ones(30)
    )
    q = np.r_[0, 0, 0.9, 1, 0, 0, 0, publisher.DEFAULT_MIMIC_OBS["walker"][6:]]
    obj.solve_numpy.return_value = q[None]
    return obj


class WalkerRoboKitTest(unittest.TestCase):
    def test_selection_and_legacy_overrides(self):
        self.assertEqual(arguments().walker_retarget_backend, "gmr")
        self.assertFalse(arguments(*BACKEND).walker_gmr)
        self.assertFalse(arguments("--no-walker-gmr").walker_gmr)
        with patch(
            "deployment.configuration.load_yaml_config",
            return_value={
                **vars(arguments()),
                "walker_retarget_backend": "robokit",
                "robokit_device": "cuda:0",
                "robokit_hold_feet": True,
            },
        ):
            self.assertEqual(arguments("--walker-gmr").walker_retarget_backend, "gmr")
            self.assertEqual(arguments("--walker-retarget-backend", "gmr").walker_retarget_backend, "gmr")
            self.assertTrue(arguments().robokit_hold_feet)
            self.assertFalse(arguments("--no-robokit-hold-feet").robokit_hold_feet)
            self.assertEqual(arguments().robokit_device, "cuda:0")
            self.assertEqual(arguments("--robokit-device", "cpu").robokit_device, "cpu")
        for options in (
            BACKEND + ["--walker-gmr"],
            BACKEND + ["--robot", "unitree_g1"],
            ["--robokit-device", "cpu"],
            ["--walker-retarget-backend", "invalid"],
        ):
            with (
                self.subTest(options=options),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                arguments(*options)

    def test_publisher_robokit_defaults_and_overrides(self):
        for options, device, hold in (
            ([], "cpu", False),
            (["--robokit-device", "cuda:0", "--robokit-hold-feet"], "cuda:0", True),
            (["--no-robokit-hold-feet"], "cpu", False),
        ):
            with self.subTest(options=options), patch.object(rk, "WalkerRoboKit") as backend:
                args = arguments(*BACKEND, *options)
                publisher.XRobotTeleopToSim(args).initialize_retarget()
                backend.assert_called_once_with(
                    args.actual_human_height, JOINTS, 50, device=device, hold_feet=hold
                )

    def test_missing_dependency_has_no_live_side_effects_or_fallback(self):
        pub = publisher.XRobotTeleopToSim(arguments(*BACKEND))
        with (
            patch.dict(sys.modules, {"robokit.helpers.humanoid_retargeting.config": None}),
            patch.object(publisher, "GMR") as gmr,
            patch.object(publisher, "XRobotStreamer") as stream,
            patch.object(publisher.redis, "Redis") as redis,
            patch.object(publisher, "print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "setup_walker_robokit"):
                pub.initialize()
            gmr.assert_not_called()
            stream.assert_not_called()
            redis.assert_not_called()

    def test_mapping_ground_scale_and_unmodified_input(self):
        ik = solver()
        with patch.object(rk, "_online_solver", return_value=ik):
            backend = rk.WalkerRoboKit(1.80, JOINTS)
        ik.warmup.assert_called_once_with(batch_size=1)
        ik.reset.assert_called_once_with()
        human = skeleton(lift=0.09)
        q = backend.retarget(human)
        self.assertEqual(human, skeleton(lift=0.09))
        frame = ik.solve_numpy.call_args.args[0][0]
        np.testing.assert_allclose(frame[[0, 2], 2], [0.057, 0.057 + 0.09 * 1.65 / 1.80])
        np.testing.assert_allclose(frame[2, :2], [1.2, -2.4 + 0.12 * 1.65 / 1.80])
        np.testing.assert_allclose(frame[2, 3:], human["Left_Foot"][1])
        np.testing.assert_array_equal(q[:2], human["Pelvis"][0][:2])
        self.assertAlmostEqual(backend.sole_height(q), 0.0, places=9)
        del human["Left_Ankle"]
        np.testing.assert_allclose(backend.retarget(human), q)
        np.testing.assert_allclose(ik.solve_numpy.call_args.args[0][0], frame)
        self.assertEqual(ik.solve_numpy.return_value[0, 2], 0.9)

    def test_rejects_bad_model_and_nonfinite_poses(self):
        ik = solver()
        with patch.object(rk, "_online_solver", return_value=ik):
            with self.assertRaisesRegex(ValueError, "ordered joints"):
                rk.WalkerRoboKit(1.65, JOINTS[::-1])
            backend = rk.WalkerRoboKit(1.65, JOINTS)
        human = skeleton()
        human["Head"][0][2] = np.nan
        with self.assertRaisesRegex(ValueError, "PICO input"):
            backend.retarget(human)
        for invalid in (np.zeros((1, 36)), np.full((1, 37), np.nan), np.zeros((1, 37))):
            ik.solve_numpy.return_value = invalid
            with self.assertRaisesRegex(ValueError, "RoboKit"):
                backend.retarget(skeleton())

    def test_button_edges_fixed_blends_pause_and_recording(self):
        ik = solver()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(rk, "_online_solver", return_value=ik) as factory,
            patch.object(publisher, "GMR") as gmr,
            patch.object(publisher, "XRobotStreamer") as stream,
            patch.object(publisher.redis, "Redis"),
            patch.object(publisher, "print"),
            patch.object(publisher, "time") as clock,
        ):
            clock.time.return_value = 10.0
            clock.time_ns.return_value = 33
            stream.return_value.body_joint_names = [f"point{i}" for i in range(24)]
            args = arguments(*BACKEND, "--robokit-hold-feet", "--record-skeleton", directory)
            args.wait_for_xrobot_data = False
            pub = publisher.XRobotTeleopToSim(args)
            pub.initialize()
            factory.assert_called_once_with(50, "cpu", True)
            gmr.assert_not_called()
            np.testing.assert_array_equal(pub.get_retarget_obs(skeleton()), pub.default_mimic_obs)
            obs = pub.get_retarget_obs(skeleton())
            sm = pub.state_machine

            def tick(button, now, target):
                clock.time.return_value = now
                sm.update({"RightController": {"key_one": button}})
                pub.handle_state_transition(target)
                return pub.select_mimic_obs(target)

            np.testing.assert_array_equal(tick(True, 11, obs), pub.default_mimic_obs)
            np.testing.assert_allclose(tick(True, 11.5, obs + 1), (pub.default_mimic_obs + obs) / 2)
            np.testing.assert_array_equal(tick(False, 12, obs + 1), obs)
            held = tick(True, 13, obs + 2)
            np.testing.assert_array_equal(held, obs)
            np.testing.assert_array_equal(tick(False, 14, obs + 3), held)
            pub.redis_pipeline.reset_mock()
            pub.publish_mimic_obs(held, gmr_qpos=pub.last_qpos)
            data = {c.args[0]: c.args[1] for c in pub.redis_pipeline.set.call_args_list}
            self.assertEqual(json.loads(data["gmr_pose_walker"]), [data["t_action"], "hold"])
            np.testing.assert_array_equal(tick(True, 15, obs + 4), held)
            np.testing.assert_array_equal(tick(False, 16, obs + 5), obs + 4)
            pub.redis_pipeline.reset_mock()
            pub.publish_mimic_obs(obs, gmr_qpos=pub.last_qpos)
            data = {c.args[0]: c.args[1] for c in pub.redis_pipeline.set.call_args_list}
            self.assertEqual(len(json.loads(data["action_body_walker"])), 36)
            self.assertEqual(json.loads(data["gmr_pose_walker"]), [data["t_action"], 33, 1.2, -2.4, 0.0])
            pub.redis_pipeline.execute.assert_called_once()
            sm.update({"LeftController": {"key_one": True}})
            self.assertEqual(sm.state, "exit")
            pub.skeleton.save()
            with np.load(pub.skeleton.path, allow_pickle=False) as recording:
                self.assertEqual(recording["retarget_backend"], "robokit")
                self.assertFalse(recording["walker_gmr"])
                self.assertTrue(recording["robokit_hold_feet"])
                self.assertEqual(recording["robokit_device"], "cpu")
                self.assertEqual(recording["gmr_qpos"].shape[-1], 37)
                self.assertEqual(recording["raw_pose_xyzw"].shape[1:], (24, 7))

    @unittest.skipUnless(importlib.util.find_spec("robokit"), "optional RoboKit environment")
    def test_real_solver_turn_squat_recovery_and_foot_lift(self):
        backend = rk.WalkerRoboKit(1.65, JOINTS)
        self.assertEqual(backend.solver.config.velocity_limit_dt, 0.02)
        self.assertEqual(backend.solver.config.hold_height, 0.0)
        held = rk.WalkerRoboKit(1.65, JOINTS, hold_feet=True)
        self.assertEqual(held.solver.config.hold_height, 0.082)
        self.assertEqual(backend.solver.config.links["left_ankle"], "ankle_roll_l_link")
        for side in ("l", "r"):
            limits = backend.solver.config.joint_limits
            self.assertEqual(limits[f"wrist_pitch_{side}_joint"], (-0.55, 0.55))
            self.assertLess(max(abs(x) for x in limits[f"shoulder_roll_{side}_joint"]), np.pi / 2)
        frames = []
        for i, span in enumerate(
            np.r_[np.full(15, 0.81), np.linspace(0.81, 0.35, 45), np.linspace(0.35, 0.81, 45), np.full(15, 0.81)]
        ):
            human = skeleton(span, yaw=min(i / 20, 2.0))
            if i == 0:
                del human["Right_Ankle"]
            q = backend.retarget(human)
            self.assertAlmostEqual(backend.sole_height(q), 0.0, places=8)
            self.assertTrue(np.all(q[7:] >= backend.model.jnt_range[1:, 0]))
            self.assertTrue(np.all(q[7:] <= backend.model.jnt_range[1:, 1]))
            frames.append(q)
        self.assertLess(frames[59][2], 0.7)
        self.assertGreater(frames[-1][2], 0.85)
        yaw = Rotation.from_quat(frames[-1][3:7], scalar_first=True).as_euler("xyz")[2]
        self.assertAlmostEqual(yaw, 2.0, delta=0.05)
        for lift in np.linspace(0, 0.1, 15):
            q = backend.retarget(skeleton(lift=lift, yaw=2.0))
        backend.sole_height(q)
        self.assertGreater(
            backend.fk.body("ankle_roll_l_link").xpos[2] - backend.fk.body("ankle_roll_r_link").xpos[2], 0.07
        )
