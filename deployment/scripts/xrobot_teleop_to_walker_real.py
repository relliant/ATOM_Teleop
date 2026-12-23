#!/usr/bin/env python3
"""Run the Walker whole-body mimic policy on the real robot.

The process owns the complete real-time chain:

    XRobo/PICO -> GMR -> Walker mimic observation -> ONNX policy
        -> /leg/cmd_pos, /waist/cmd_pos, /head/cmd_pos, /arm/cmd_pos

The Walker SDK exposes two head motors (IDs 2 and 3).  The policy still has
three head DOFs, so head_roll is held at its configured default unless a
third head motor is explicitly supplied on the command line.
"""

import argparse
import os
import threading
import time
from collections import deque

import numpy as np
from rich import print

import xrobotoolkit_sdk as xrt
from general_motion_retargeting import GeneralMotionRetargeting as GMR, XRobotStreamer

from deployment.data_utils.params import DEFAULT_MIMIC_OBS
from deployment.configuration import configured_parser, default_config_path
from deployment.data_utils.rot_utils import (
    euler_from_quaternion_np,
    quat_diff_np,
    quat_rotate_inverse_np,
)
from deployment.policy_runtime import load_onnx_policy
from deployment.robot_specs import get_robot_spec

try:
    import rclpy
    from bodyctrl_msgs.msg import CmdSetMotorPosition, SetMotorPosition, MotorStatusMsg
    from sensor_msgs.msg import Imu, JointState
except ImportError:
    rclpy = None
    CmdSetMotorPosition = None
    SetMotorPosition = None
    MotorStatusMsg = None
    Imu = None
    JointState = None


WALKER_POLICY_JOINTS = [
    "hip_roll_l_joint", "hip_pitch_l_joint", "hip_yaw_l_joint",
    "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
    "hip_roll_r_joint", "hip_pitch_r_joint", "hip_yaw_r_joint",
    "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
    "waist_yaw_joint", "head_yaw_joint", "head_pitch_joint", "head_roll_joint",
    "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint", "wrist_roll_l_joint",
    "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint",
]

LEG_MOTOR_IDS = [51, 52, 53, 54, 55, 56, 61, 62, 63, 64, 65, 66]
WAIST_MOTOR_IDS = [31]
ARM_MOTOR_IDS = [11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27]
DEFAULT_HEAD_MOTOR_IDS = [2, 3]

LEG_POLICY_INDICES = list(range(0, 12))
WAIST_POLICY_INDICES = [12]
DEFAULT_HEAD_POLICY_INDICES = [13, 14]
ARM_POLICY_INDICES = list(range(16, 30))

# Joint limits from assets/walker/urdf/walker_tienkung_ei_nofinger_simple_collision.urdf.
# They protect the SDK position interface when a policy output is outside the
# simulation model range. The --disable_joint_limits option is intentionally
# explicit because real motor zero conventions must be verified first.
WALKER_POLICY_LIMITS = np.array([
    [-0.7854, 0.7854], [-2.7925, 2.0944], [-1.0472, 1.0472], [0.0, 2.3911],
    [-1.2217, 0.5236], [-0.5236, 0.5236],
    [-0.7854, 0.7854], [-2.7925, 2.0944], [-1.0472, 1.0472], [0.0, 2.3911],
    [-1.2217, 0.5236], [-0.5236, 0.5236],
    [-2.9671, 3.1416], [-1.5708, 1.5708], [-0.4363, 0.4363], [-0.4538, 0.4538],
    [-2.9671, 2.9671], [-0.2618, 2.6180], [-2.9671, 2.9671],
    [-2.6180, 0.2618], [-2.9671, 2.9671], [-0.7854, 1.0472], [-1.6581, 1.3090],
    [-2.9671, 2.9671], [-2.6180, 0.2618], [-2.9671, 2.9671],
    [-2.6180, 0.2618], [-2.9671, 2.9671], [-0.7854, 1.0472], [-1.3090, 1.6581],
], dtype=np.float32)


def get_trigger_value(controller_data, controller_name):
    value = controller_data.get(controller_name, {}).get("index_trig", 0.0)
    values = np.asarray(value, dtype=np.float32).reshape(-1)
    return float(np.clip(values[0], 0.0, 1.0)) if values.size else 0.0


def get_button_value(controller_data, controller_name, field, threshold):
    if field == "right_trigger":
        return get_trigger_value(controller_data, "RightController") > threshold
    if field == "left_trigger":
        return get_trigger_value(controller_data, "LeftController") > threshold

    controller = controller_data.get(controller_name, {})
    if field in ("right_grip", "left_grip"):
        value = np.asarray(controller.get("grip", 0.0), dtype=np.float32).reshape(-1)
        return bool(value.size and value[0] > threshold)
    return bool(controller.get(field, False))


def describe_button_field(field):
    return {
        "key_one": "A (right) / X (left)",
        "key_two": "B (right) / Y (left)",
        "axis_click": "stick click",
        "menu_button": "menu",
        "right_trigger": "right trigger",
        "left_trigger": "left trigger",
        "right_grip": "right grip",
        "left_grip": "left grip",
    }.get(field, field)


def extract_mimic_obs(qpos, last_qpos, dt, robot_spec):
    """Match xrobot_teleop_to_sim.py and Walker training-time slicing."""
    root_pos = np.asarray(qpos[0:3], dtype=np.float32)
    last_root_pos = np.asarray(last_qpos[0:3], dtype=np.float32)
    root_quat = np.asarray(qpos[3:7], dtype=np.float32)
    last_root_quat = np.asarray(last_qpos[3:7], dtype=np.float32)
    robot_joints = np.asarray(qpos[7:], dtype=np.float32)
    if robot_joints.shape != (robot_spec.num_actions,):
        raise ValueError(f"GMR returned {robot_joints.shape[0]} joints, expected {robot_spec.num_actions}.")

    dt = max(float(dt), 1e-3)
    base_vel = (root_pos - last_root_pos) / dt
    base_ang_vel = quat_diff_np(last_root_quat, root_quat, scalar_first=True) / dt
    roll, pitch, _ = euler_from_quaternion_np(root_quat.reshape(1, -1), scalar_first=True)
    base_vel_local = quat_rotate_inverse_np(root_quat, base_vel, scalar_first=True)
    base_ang_vel_local = quat_rotate_inverse_np(root_quat, base_ang_vel, scalar_first=True)
    mimic_obs = np.concatenate([
        base_vel_local[:2], root_pos[2:3], roll, pitch,
        base_ang_vel_local[2:3], robot_joints,
    ]).astype(np.float32)
    if mimic_obs.shape != (robot_spec.n_mimic_obs,):
        raise ValueError(f"Walker mimic observation has shape {mimic_obs.shape}, expected {(robot_spec.n_mimic_obs,)}.")
    return mimic_obs


def interpolate_pose(start, end, alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blend = alpha * alpha * alpha * (10.0 - 15.0 * alpha + 6.0 * alpha * alpha)
    return (start + (end - start) * blend).astype(np.float32)


def rate_limit(previous, target, max_step):
    return (previous + np.clip(target - previous, -max_step, max_step)).astype(np.float32)


def build_inspire_hand_position(close_ratio, thumb_rotation):
    open_ratio = 1.0 - float(np.clip(close_ratio, 0.0, 1.0))
    return np.array([
        open_ratio, open_ratio, open_ratio, open_ratio, open_ratio,
        float(thumb_rotation),
    ], dtype=np.float32)


class TeleopState:
    def __init__(self, toggle_field, exit_field, threshold):
        self.state = "idle"
        self.previous_state = "idle"
        self.toggle_field = toggle_field
        self.exit_field = exit_field
        self.threshold = threshold
        self.toggle_was_pressed = False
        self.exit_was_pressed = False

    def update(self, controller_data):
        self.previous_state = self.state
        toggle = get_button_value(controller_data, "RightController", self.toggle_field, self.threshold)
        exit_pressed = get_button_value(controller_data, "LeftController", self.exit_field, self.threshold)
        toggle_just_pressed = toggle and not self.toggle_was_pressed
        exit_just_pressed = exit_pressed and not self.exit_was_pressed
        if exit_just_pressed:
            self.state = "exit"
        elif toggle_just_pressed:
            self.state = {"idle": "teleop", "teleop": "pause", "pause": "teleop"}[self.state]
        self.toggle_was_pressed = toggle
        self.exit_was_pressed = exit_pressed


class WalkerRealController:
    def __init__(self, args):
        self.args = args
        self.spec = get_robot_spec("walker")
        self.default_mimic = DEFAULT_MIMIC_OBS["walker"].astype(np.float32)
        self.default_dof_pos = self.spec.default_dof_pos.astype(np.float32).copy()
        self.last_action = np.zeros(self.spec.num_actions, dtype=np.float32)
        self.current_target = self.default_dof_pos.copy()
        self.last_policy_target = self.default_dof_pos.copy()
        self.last_qpos = None
        self.last_retarget_time = time.monotonic()
        self.last_mimic_obs = self.default_mimic.copy()
        self.current_retarget_obs = None
        self.last_retarget_obs_time = 0.0
        self.proprio_history = deque(maxlen=self.spec.history_len)
        self.proprio_history_initialized = False
        self.state_machine = TeleopState(
            args.toggle_button_field, args.exit_button_field, args.trigger_combo_threshold,
        )
        self.state_lock = threading.Lock()
        self.motor_pos = {}
        self.motor_vel = {}
        self.motor_error = {}
        self.status_time = {}
        self.imu = None
        self.imu_time = 0.0
        self.node = None
        self.publishers = {}
        self.streamer = None
        self.retarget = None
        self.policy = None
        self.frame_count = 0
        self.last_diag_time = time.monotonic()
        self.last_human_stale_warn_time = 0.0
        self.last_fps_time = time.monotonic()
        self.policy_count = 0

        head_ids = list(args.head_motor_ids)
        if len(head_ids) not in (2, 3):
            raise ValueError("--head_motor_ids must contain two SDK head IDs (2,3), or three IDs for a 3-DOF head.")
        self.head_motor_ids = head_ids
        self.head_policy_indices = [13, 14] if len(head_ids) == 2 else [13, 14, 15]
        self.motor_id_to_policy_index = {}
        for ids, indices in (
            (LEG_MOTOR_IDS, LEG_POLICY_INDICES),
            (WAIST_MOTOR_IDS, WAIST_POLICY_INDICES),
            (self.head_motor_ids, self.head_policy_indices),
            (ARM_MOTOR_IDS, ARM_POLICY_INDICES),
        ):
            for motor_id, index in zip(ids, indices):
                if motor_id in self.motor_id_to_policy_index:
                    raise ValueError(f"Duplicate Walker motor ID {motor_id}.")
                self.motor_id_to_policy_index[motor_id] = index
        self.required_motor_ids = set(self.motor_id_to_policy_index)

    def initialize(self):
        if XRobotStreamer is None:
            raise RuntimeError("XRobotStreamer is unavailable; install xrobotoolkit_sdk in this environment.")
        if any(value is None for value in (rclpy, CmdSetMotorPosition, SetMotorPosition, MotorStatusMsg, Imu, JointState)):
            raise RuntimeError(
                "Walker real teleop requires rclpy, bodyctrl_msgs, sensor_msgs and geometry_msgs from the Walker ROS2 workspace."
            )
        if not os.path.exists(self.args.policy):
            raise FileNotFoundError(self.args.policy)

        if self.args.start_xrobot_service:
            self.start_xrobot_service()
        self.streamer = XRobotStreamer()
        if self.args.wait_for_xrobot_data:
            self.wait_for_xrobot_data()
        self.retarget = GMR(src_human="xrobot", tgt_robot="walker", actual_human_height=self.args.actual_human_height)
        self.policy = load_onnx_policy(self.args.policy, self.args.device)
        self.validate_policy_shape()

        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node("xrobot_teleop_to_walker_real")
        self.publishers["leg"] = self.node.create_publisher(CmdSetMotorPosition, self.args.leg_cmd_topic, 10)
        self.publishers["waist"] = self.node.create_publisher(CmdSetMotorPosition, self.args.waist_cmd_topic, 10)
        self.publishers["head"] = self.node.create_publisher(CmdSetMotorPosition, self.args.head_cmd_topic, 10)
        self.publishers["arm"] = self.node.create_publisher(CmdSetMotorPosition, self.args.arm_cmd_topic, 10)
        self.publishers["left_hand"] = self.node.create_publisher(JointState, self.args.inspire_left_hand_topic, 10)
        self.publishers["right_hand"] = self.node.create_publisher(JointState, self.args.inspire_right_hand_topic, 10)
        self.node.create_subscription(MotorStatusMsg, self.args.leg_status_topic, lambda msg: self.status_callback(msg, "leg"), 50)
        self.node.create_subscription(MotorStatusMsg, self.args.waist_status_topic, lambda msg: self.status_callback(msg, "waist"), 50)
        self.node.create_subscription(MotorStatusMsg, self.args.head_status_topic, lambda msg: self.status_callback(msg, "head"), 50)
        self.node.create_subscription(MotorStatusMsg, self.args.arm_status_topic, lambda msg: self.status_callback(msg, "arm"), 50)
        self.node.create_subscription(Imu, self.args.imu_topic, self.imu_callback, 50)

        print("[bold cyan]Waiting for Walker motor status and IMU...[/bold cyan]")
        self.wait_for_robot_state()
        qpos, _, _, _ = self.read_robot_state()
        self.current_target = qpos.copy()
        self.last_policy_target = qpos.copy()
        if self.args.publish_commands:
            self.publish_hands(0.0, 0.0)

        print("[bold green]Walker real whole-body teleop ready[/bold green]")
        print(f"  policy: {self.args.policy}")
        print(f"  commands: {'ENABLED' if self.args.publish_commands else 'DRY RUN (no motor commands)'}")
        print(f"  policy input/output: {self.spec.total_obs_size} -> {self.spec.num_actions}")
        print(
            "[bold yellow]Controls[/bold yellow]: "
            f"{describe_button_field(self.args.toggle_button_field)} toggles idle/teleop/pause; "
            f"{describe_button_field(self.args.exit_button_field)} exits; "
            "left/right index triggers control Inspire hand close ratio."
        )
        print("[bold yellow]Safety[/bold yellow]: left X exits and interpolates all commanded joints to Walker default pose.")

    def validate_policy_shape(self):
        inputs = self.policy.session.get_inputs()[0].shape
        outputs = self.policy.session.get_outputs()[0].shape
        if isinstance(inputs[-1], int) and inputs[-1] != self.spec.total_obs_size:
            raise ValueError(f"Walker policy input is {inputs[-1]}, expected {self.spec.total_obs_size}.")
        if isinstance(outputs[-1], int) and outputs[-1] != self.spec.num_actions:
            raise ValueError(f"Walker policy output is {outputs[-1]}, expected {self.spec.num_actions}.")

    def start_xrobot_service(self):
        if not os.path.exists(self.args.xrobot_service_script):
            print(f"[bold yellow]XRobot service not found[/bold yellow]: {self.args.xrobot_service_script}")
            return
        import subprocess
        subprocess.Popen(["bash", self.args.xrobot_service_script])

    def wait_for_xrobot_data(self):
        start = time.monotonic()
        while not xrt.is_body_data_available():
            if self.args.xrobot_wait_timeout > 0 and time.monotonic() - start > self.args.xrobot_wait_timeout:
                raise TimeoutError("XRoboToolkit SDK did not receive body data before timeout.")
            time.sleep(0.1)
        print("[bold green]XRoboToolkit body data ready.[/bold green]")

    def status_callback(self, msg, group):
        now = time.monotonic()
        with self.state_lock:
            for status in msg.status:
                motor_id = int(status.name)
                self.motor_pos[motor_id] = float(status.pos)
                self.motor_vel[motor_id] = float(status.speed)
                self.motor_error[motor_id] = int(status.error)
                self.status_time[motor_id] = now

    def imu_callback(self, msg):
        with self.state_lock:
            self.imu = msg
            self.imu_time = time.monotonic()

    def spin_once(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def missing_motor_ids(self):
        with self.state_lock:
            return sorted(self.required_motor_ids - set(self.motor_pos))

    def wait_for_robot_state(self):
        start = time.monotonic()
        last_print = 0.0
        while True:
            self.spin_once()
            missing = self.missing_motor_ids()
            with self.state_lock:
                imu_ready = self.imu is not None
            if not missing and imu_ready:
                print(f"[bold green]Walker state ready[/bold green]: {len(self.required_motor_ids)} motor IDs + IMU")
                return
            now = time.monotonic()
            if now - last_print > 1.0:
                print(f"[bold yellow]Waiting for Walker state[/bold yellow]: missing_motors={missing}, imu={imu_ready}")
                last_print = now
            if self.args.state_wait_timeout > 0 and now - start > self.args.state_wait_timeout:
                raise TimeoutError(f"Walker state timeout; missing motor IDs={missing}, imu={imu_ready}.")
            time.sleep(0.01)

    def read_robot_state(self):
        with self.state_lock:
            dof_pos = self.default_dof_pos.copy()
            dof_vel = np.zeros(self.spec.num_actions, dtype=np.float32)
            now = time.monotonic()
            for motor_id, policy_index in self.motor_id_to_policy_index.items():
                age = now - self.status_time.get(motor_id, 0.0)
                if age > self.args.sensor_stale_timeout:
                    raise RuntimeError(f"Walker motor {motor_id} status is stale ({age:.3f}s).")
                dof_pos[policy_index] = self.motor_pos[motor_id]
                dof_vel[policy_index] = self.motor_vel.get(motor_id, 0.0)
            imu = self.imu
            imu_age = time.monotonic() - self.imu_time
        if imu is None or imu_age > self.args.sensor_stale_timeout:
            raise RuntimeError(f"Walker IMU is stale ({imu_age:.3f}s).")
        quat = np.array([
            float(imu.orientation.w), float(imu.orientation.x),
            float(imu.orientation.y), float(imu.orientation.z),
        ], dtype=np.float32)
        quat_norm = np.linalg.norm(quat)
        if quat_norm < 1e-6:
            raise RuntimeError("Walker IMU returned a zero quaternion.")
        quat /= quat_norm
        ang_vel = np.array([
            float(imu.angular_velocity.x), float(imu.angular_velocity.y), float(imu.angular_velocity.z),
        ], dtype=np.float32)
        return dof_pos, dof_vel, quat, ang_vel

    def get_retarget_obs(self, smplx_data):
        if smplx_data is None:
            return None
        now = time.monotonic()
        dt = max(now - self.last_retarget_time, 1e-3)
        self.last_retarget_time = now
        qpos = np.asarray(self.retarget.retarget(smplx_data, offset_to_ground=True), dtype=np.float32)
        if self.last_qpos is None:
            retarget_obs = self.default_mimic.copy()
        else:
            retarget_obs = extract_mimic_obs(qpos, self.last_qpos, dt, self.spec)
        self.last_qpos = qpos
        return retarget_obs

    def make_observation(self, mimic_obs, dof_pos, dof_vel, quat, ang_vel):
        roll, pitch, _ = euler_from_quaternion_np(quat.reshape(1, -1), scalar_first=True)
        proprio = np.concatenate([
            ang_vel * 0.25,
            roll, pitch,
            dof_pos - self.default_dof_pos,
            dof_vel * 0.05,
            self.last_action,
        ]).astype(np.float32)
        obs_full = np.concatenate([mimic_obs, proprio]).astype(np.float32)
        if not self.proprio_history_initialized:
            self.proprio_history.clear()
            for _ in range(self.spec.history_len):
                self.proprio_history.append(obs_full.copy())
            self.proprio_history_initialized = True
        obs_hist = np.asarray(self.proprio_history, dtype=np.float32).reshape(-1)
        self.proprio_history.append(obs_full.copy())
        obs_buf = np.concatenate([obs_full, obs_hist, mimic_obs]).astype(np.float32)
        if obs_buf.shape != (self.spec.total_obs_size,):
            raise ValueError(f"Walker observation has {obs_buf.size} values, expected {self.spec.total_obs_size}.")
        return obs_buf

    def infer_target(self, mimic_obs, state):
        dof_pos, dof_vel, quat, ang_vel = state
        obs = self.make_observation(mimic_obs, dof_pos, dof_vel, quat, ang_vel)
        raw_action = self.policy(obs[None, :]).numpy().reshape(-1).astype(np.float32)
        self.policy_count += 1
        self.last_action = np.clip(raw_action, -10.0, 10.0)
        target = self.default_dof_pos + self.last_action * self.spec.action_scale
        if not self.args.disable_joint_limits:
            target = np.clip(target, WALKER_POLICY_LIMITS[:, 0], WALKER_POLICY_LIMITS[:, 1])
        return target.astype(np.float32), obs

    def publish_targets(self, target):
        stamp = self.node.get_clock().now().to_msg()
        groups = (
            ("leg", self.args.leg_cmd_topic, LEG_MOTOR_IDS, LEG_POLICY_INDICES),
            ("waist", self.args.waist_cmd_topic, WAIST_MOTOR_IDS, WAIST_POLICY_INDICES),
            ("head", self.args.head_cmd_topic, self.head_motor_ids, self.head_policy_indices),
            ("arm", self.args.arm_cmd_topic, ARM_MOTOR_IDS, ARM_POLICY_INDICES),
        )
        for group, _, motor_ids, indices in groups:
            msg = CmdSetMotorPosition()
            msg.header.stamp = stamp
            msg.header.frame_id = group
            for motor_id, policy_index in zip(motor_ids, indices):
                cmd = SetMotorPosition()
                cmd.name = int(motor_id)
                cmd.pos = float(target[policy_index])
                cmd.spd = float(self.args.motor_speed)
                cmd.cur = float(self.args.motor_current)
                msg.cmds.append(cmd)
            self.publishers[group].publish(msg)

    def publish_hands(self, left_ratio, right_ratio):
        stamp = self.node.get_clock().now().to_msg()
        names = ["1", "2", "3", "4", "5", "6"]
        for side, ratio in (("left_hand", left_ratio), ("right_hand", right_ratio)):
            msg = JointState()
            msg.header.stamp = stamp
            msg.name = names
            msg.position = build_inspire_hand_position(ratio, self.args.inspire_thumb_rotation).tolist()
            self.publishers[side].publish(msg)

    def publish_or_log_target(self, target, state):
        with self.state_lock:
            motor_errors = {motor_id: error for motor_id, error in self.motor_error.items() if error}
        if self.args.publish_commands and motor_errors and not self.args.allow_motor_errors:
            raise RuntimeError(
                f"Walker motor error(s) reported {motor_errors}; refusing to publish commands. "
                "Use --allow_motor_errors only after checking the SDK error codes."
            )
        if self.args.publish_commands:
            self.publish_targets(target)
        now = time.monotonic()
        if now - self.last_diag_time >= self.args.diag_interval:
            delta = np.abs(target - state[0])
            print(
                "[bold cyan]WALKER REAL DIAG[/bold cyan] "
                f"state={self.state_machine.state}; policy_steps={self.policy_count}; "
                f"target_delta mean/max={float(delta.mean()):.4f}/{float(delta.max()):.4f}; "
                f"motor_errors={motor_errors or 'none'}; commands={'on' if self.args.publish_commands else 'dry-run'}"
            )
            self.last_diag_time = now

    def interpolate_to_default(self):
        start_target = self.current_target.copy()
        start_time = time.monotonic()
        while True:
            alpha = (time.monotonic() - start_time) / max(self.args.return_duration, 1e-3)
            self.current_target = interpolate_pose(start_target, self.default_dof_pos, alpha)
            self.publish_or_log_target(self.current_target, (self.current_target, None, None, None))
            if alpha >= 1.0:
                break
            time.sleep(1.0 / self.args.target_fps)

    def run(self):
        self.initialize()
        try:
            while True:
                loop_start = time.monotonic()
                self.spin_once()
                smplx_data, _, _, controller_data, _ = self.streamer.get_current_frame()
                if controller_data is not None:
                    self.state_machine.update(controller_data)
                    if self.args.publish_commands:
                        self.publish_hands(
                            get_trigger_value(controller_data, "LeftController"),
                            get_trigger_value(controller_data, "RightController"),
                        )
                    if self.state_machine.state != self.state_machine.previous_state:
                        print(
                            f"[bold magenta]Walker real teleop state[/bold magenta]: "
                            f"{self.state_machine.previous_state} -> {self.state_machine.state}"
                        )
                        if self.state_machine.state == "teleop":
                            self.proprio_history_initialized = False
                            self.last_action.fill(0.0)

                if self.state_machine.state == "exit":
                    print("[bold red]Left X requested exit; returning Walker to default pose.[/bold red]")
                    self.interpolate_to_default()
                    break

                current_retarget_obs = self.get_retarget_obs(smplx_data)
                if current_retarget_obs is not None:
                    self.current_retarget_obs = current_retarget_obs.copy()
                    self.last_retarget_obs_time = time.monotonic()
                state = self.read_robot_state()
                human_data_fresh = (
                    self.current_retarget_obs is not None
                    and time.monotonic() - self.last_retarget_obs_time <= self.args.human_stale_timeout
                )
                if self.state_machine.state == "teleop" and human_data_fresh:
                    target, _ = self.infer_target(self.current_retarget_obs, state)
                    self.last_policy_target = target.copy()
                    max_step = self.args.max_joint_speed / self.args.target_fps
                    self.current_target = rate_limit(self.current_target, target, max_step)
                elif self.state_machine.state == "teleop" and not human_data_fresh:
                    now = time.monotonic()
                    if now - self.last_human_stale_warn_time >= 1.0:
                        print("[bold yellow]XRobo body frame is stale; holding the last Walker target.[/bold yellow]")
                        self.last_human_stale_warn_time = now
                elif self.state_machine.state == "idle":
                    # Hold the startup pose until the operator explicitly enables policy control.
                    self.current_target = self.current_target.copy()
                else:
                    self.current_target = self.current_target.copy()
                self.publish_or_log_target(self.current_target, state)
                self.frame_count += 1
                elapsed = time.monotonic() - loop_start
                if elapsed < 1.0 / self.args.target_fps:
                    time.sleep(1.0 / self.args.target_fps - elapsed)
        finally:
            self.shutdown()

    def shutdown(self):
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if rclpy is not None and rclpy.ok():
            rclpy.shutdown()
        try:
            xrt.close()
        except Exception:
            pass


def parse_args():
    keys = (
        "policy", "device", "actual_human_height", "target_fps", "motor_speed", "motor_current",
        "max_joint_speed", "return_duration", "publish_commands", "allow_motor_errors",
        "disable_joint_limits", "diag_interval", "state_wait_timeout", "sensor_stale_timeout",
        "human_stale_timeout", "head_motor_ids", "leg_cmd_topic", "waist_cmd_topic", "head_cmd_topic",
        "arm_cmd_topic", "leg_status_topic", "waist_status_topic", "head_status_topic", "arm_status_topic",
        "imu_topic", "inspire_left_hand_topic", "inspire_right_hand_topic", "inspire_thumb_rotation",
        "toggle_button_field", "exit_button_field", "trigger_combo_threshold", "wait_for_xrobot_data",
        "xrobot_wait_timeout", "start_xrobot_service", "xrobot_service_script",
    )
    parser = configured_parser(
        "Run the Walker 30-DOF mimic policy on the real Walker robot.",
        default_config_path("robot/walker/teleop_real.yaml"),
        required_keys=keys,
    )
    parser.add_argument("--policy", default=None, help="Walker ONNX policy with 1477 inputs and 30 outputs.")
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--actual_human_height", type=float)
    parser.add_argument("--target_fps", type=int)
    parser.add_argument("--motor_speed", type=float)
    parser.add_argument("--motor_current", type=float)
    parser.add_argument("--max_joint_speed", type=float)
    parser.add_argument("--return_duration", type=float)
    parser.add_argument("--publish_commands", action=argparse.BooleanOptionalAction)
    parser.add_argument("--allow_motor_errors", action=argparse.BooleanOptionalAction)
    parser.add_argument("--disable_joint_limits", action=argparse.BooleanOptionalAction)
    parser.add_argument("--diag_interval", type=float)
    parser.add_argument("--state_wait_timeout", type=float)
    parser.add_argument("--sensor_stale_timeout", type=float)
    parser.add_argument("--human_stale_timeout", type=float)
    parser.add_argument("--head_motor_ids", type=int, nargs="+")
    for name in (
        "leg_cmd_topic", "waist_cmd_topic", "head_cmd_topic", "arm_cmd_topic", "leg_status_topic",
        "waist_status_topic", "head_status_topic", "arm_status_topic", "imu_topic",
        "inspire_left_hand_topic", "inspire_right_hand_topic", "xrobot_service_script",
    ):
        parser.add_argument(f"--{name}")
    parser.add_argument("--inspire_thumb_rotation", type=float)
    parser.add_argument("--toggle_button_field")
    parser.add_argument("--exit_button_field")
    parser.add_argument("--trigger_combo_threshold", type=float)
    parser.add_argument("--wait_for_xrobot_data", action=argparse.BooleanOptionalAction)
    parser.add_argument("--xrobot_wait_timeout", type=float)
    parser.add_argument("--start_xrobot_service", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    if not args.policy:
        parser.error("--policy is required (or set policy in the YAML config)")
    if args.target_fps <= 0 or args.max_joint_speed <= 0:
        parser.error("--target_fps and --max_joint_speed must be positive")
    return args


if __name__ == "__main__":
    WalkerRealController(parse_args()).run()
