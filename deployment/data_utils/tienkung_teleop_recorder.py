#!/usr/bin/env python3
"""Rich TienKung real-robot teleoperation recorder.

This recorder intentionally keeps a diagnostic/raw episode format instead of
forcing whole-body state into the older arm-only act_pick schema.
"""

import copy
import os
import pickle
import time

import numpy as np
from rich import print

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from cv_bridge import CvBridge
except ImportError:
    CvBridge = None
try:
    from rclpy.qos import (
        DurabilityPolicy,
        QoSProfile,
        ReliabilityPolicy,
        qos_profile_sensor_data,
    )
except ImportError:
    DurabilityPolicy = None
    QoSProfile = None
    ReliabilityPolicy = None
    qos_profile_sensor_data = None
try:
    from geometry_msgs.msg import WrenchStamped
except ImportError:
    WrenchStamped = None
try:
    from nav_msgs.msg import Odometry
except ImportError:
    Odometry = None
try:
    from sensor_msgs.msg import CompressedImage, Image, Imu as SensorImu, JointState, Joy
except ImportError:
    CompressedImage = None
    Image = None
    SensorImu = None
    JointState = None
    Joy = None
try:
    from tf2_msgs.msg import TFMessage
except ImportError:
    TFMessage = None
try:
    from bodyctrl_msgs.msg import CmdSetMotorPosition, MotorStatusMsg
except ImportError:
    CmdSetMotorPosition = None
    MotorStatusMsg = None
try:
    from bodyctrl_msgs.msg import MotorStatusMsg1
except ImportError:
    MotorStatusMsg1 = None
try:
    from bodyctrl_msgs.msg import SbusData
except ImportError:
    SbusData = None
try:
    from bodyctrl_msgs.msg import Imu as BodyctrlImu
except ImportError:
    BodyctrlImu = None
try:
    from tienkung_interfaces.msg import MotionReference
except ImportError:
    MotionReference = None
try:
    from hric_msgs.msg import FloatBaseRPYZ, MotionStatus
except ImportError:
    FloatBaseRPYZ = None
    MotionStatus = None


TIENKUNG_LEG_MOTOR_IDS = [51, 52, 53, 54, 55, 56, 61, 62, 63, 64, 65, 66]
HAND_NAMES = ["1", "2", "3", "4", "5", "6"]
JOY_BUTTON_INDEX = {"A": 0, "B": 1, "X": 2, "Y": 3}


def stamp_to_sec(stamp):
    if stamp is None:
        return None
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def msg_stamp(msg):
    return stamp_to_sec(getattr(getattr(msg, "header", None), "stamp", None))


def clone(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clone(item) for item in value]
    return copy.deepcopy(value)


def vector(value, dtype=np.float32):
    if value is None:
        return np.empty(0, dtype=dtype)
    return np.asarray(value, dtype=dtype).copy()


def header_snapshot(msg):
    header = getattr(msg, "header", None)
    if header is None:
        return {}
    return {
        "stamp": msg_stamp(msg),
        "frame_id": str(getattr(header, "frame_id", "")),
    }


def joint_state_snapshot(msg):
    return {
        "header": header_snapshot(msg),
        "name": list(msg.name),
        "position": vector(msg.position),
        "velocity": vector(msg.velocity),
        "effort": vector(msg.effort),
    }


def motor_status_snapshot(msg):
    status = []
    for item in getattr(msg, "status", []):
        status.append({
            "name": int(item.name),
            "pos": float(item.pos),
            "speed": float(item.speed),
            "current": float(item.current),
            "temperature": float(getattr(item, "temperature", np.nan)),
            "error": int(getattr(item, "error", 0)),
        })
    return {"header": header_snapshot(msg), "status": status}


def motor_temperature_snapshot(msg):
    status = []
    for item in getattr(msg, "status", []):
        status.append({
            "name": int(item.name),
            "motor_temperature": float(getattr(item, "motortemperature", np.nan)),
            "mos_temperature": float(getattr(item, "mostemperature", np.nan)),
        })
    return {"header": header_snapshot(msg), "status": status}


def motor_position_command_snapshot(msg):
    commands = []
    for item in getattr(msg, "cmds", []):
        commands.append({
            "name": int(item.name),
            "pos": float(item.pos),
            "spd": float(item.spd),
            "cur": float(item.cur),
        })
    return {"header": header_snapshot(msg), "cmds": commands}


def imu_snapshot(msg):
    orientation = getattr(msg, "orientation", None)
    angular_velocity = getattr(msg, "angular_velocity", None)
    linear_acceleration = getattr(msg, "linear_acceleration", None)
    data = {
        "header": header_snapshot(msg),
        "orientation_xyzw": np.array([
            getattr(orientation, "x", np.nan),
            getattr(orientation, "y", np.nan),
            getattr(orientation, "z", np.nan),
            getattr(orientation, "w", np.nan),
        ], dtype=np.float32),
        "angular_velocity_xyz": np.array([
            getattr(angular_velocity, "x", np.nan),
            getattr(angular_velocity, "y", np.nan),
            getattr(angular_velocity, "z", np.nan),
        ], dtype=np.float32),
        "linear_acceleration_xyz": np.array([
            getattr(linear_acceleration, "x", np.nan),
            getattr(linear_acceleration, "y", np.nan),
            getattr(linear_acceleration, "z", np.nan),
        ], dtype=np.float32),
    }
    for field in (
        "orientation_covariance",
        "angular_velocity_covariance",
        "linear_acceleration_covariance",
    ):
        if hasattr(msg, field):
            data[field] = vector(getattr(msg, field), dtype=np.float64)
    if hasattr(msg, "error"):
        data["error"] = int(msg.error)
    euler = getattr(msg, "euler", None)
    if euler is not None:
        data["euler"] = {
            key: float(getattr(euler, key, np.nan))
            for key in ("roll", "pitch", "yaw")
        }
    return data


def wrench_snapshot(msg):
    wrench = msg.wrench
    return {
        "header": header_snapshot(msg),
        "force_xyz": np.array([
            wrench.force.x, wrench.force.y, wrench.force.z,
        ], dtype=np.float32),
        "torque_xyz": np.array([
            wrench.torque.x, wrench.torque.y, wrench.torque.z,
        ], dtype=np.float32),
    }


def tf_snapshot(msg):
    transforms = []
    for item in msg.transforms:
        transforms.append({
            "header": {
                "stamp": stamp_to_sec(item.header.stamp),
                "frame_id": str(item.header.frame_id),
            },
            "child_frame_id": str(item.child_frame_id),
            "translation_xyz": np.array([
                item.transform.translation.x,
                item.transform.translation.y,
                item.transform.translation.z,
            ], dtype=np.float32),
            "rotation_xyzw": np.array([
                item.transform.rotation.x,
                item.transform.rotation.y,
                item.transform.rotation.z,
                item.transform.rotation.w,
            ], dtype=np.float32),
        })
    return transforms


def odometry_snapshot(msg):
    pose = msg.pose.pose
    twist = msg.twist.twist
    return {
        "header": header_snapshot(msg),
        "position_xyz": np.array([
            pose.position.x, pose.position.y, pose.position.z,
        ], dtype=np.float32),
        "orientation_xyzw": np.array([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
        ], dtype=np.float32),
        "linear_velocity_xyz": np.array([
            twist.linear.x, twist.linear.y, twist.linear.z,
        ], dtype=np.float32),
        "angular_velocity_xyz": np.array([
            twist.angular.x, twist.angular.y, twist.angular.z,
        ], dtype=np.float32),
    }


def float_base_rpyz_snapshot(msg):
    return {
        "header": header_snapshot(msg),
        "roll": float(msg.roll),
        "pitch": float(msg.pitch),
        "yaw": float(msg.yaw),
        "z": float(msg.z),
    }


def motion_status_snapshot(msg):
    velocity = getattr(msg, "velocity", None)
    linear = getattr(velocity, "linear", None)
    angular = getattr(velocity, "angular", None)
    return {
        "header": header_snapshot(msg),
        "velocity_linear_xyz": np.array([
            getattr(linear, "x", np.nan),
            getattr(linear, "y", np.nan),
            getattr(linear, "z", np.nan),
        ], dtype=np.float32),
        "velocity_angular_xyz": np.array([
            getattr(angular, "x", np.nan),
            getattr(angular, "y", np.nan),
            getattr(angular, "z", np.nan),
        ], dtype=np.float32),
        "walk_mode": int(getattr(msg, "walk_mode", -1)),
        "is_console_control": bool(getattr(msg, "is_console_control", False)),
        "is_swing_arm": bool(getattr(msg, "is_swing_arm", False)),
        "error_code": int(getattr(msg, "error_code", 0)),
    }


def sbus_snapshot(msg):
    data = {
        "header": header_snapshot(msg),
        "key_event_new": int(getattr(msg, "key_event_new", 0)),
        "key_event_old": int(getattr(msg, "key_event_old", 0)),
    }
    for name in (
        "button_a", "button_b", "button_c", "button_d",
        "button_e", "button_f", "button_g", "button_h",
    ):
        data[name] = int(getattr(msg, name, 0))
    for name in ("x1", "y1", "x2", "y2"):
        data[name] = float(getattr(msg, name, 0.0))
    return data


class TienkungTeleopRecorder:
    """Collect one or more B/Y-controlled TienKung teleoperation episodes."""

    def __init__(self, node, args, body_joint_names):
        if CvBridge is None or cv2 is None:
            raise RuntimeError("TienKung recording requires cv_bridge and opencv-python.")
        self.node = node
        self.args = args
        self.body_joint_names = list(body_joint_names)
        self.bridge = CvBridge()
        self.latest = {}
        self.latest_stamp = {}
        self.latest_images = {}
        self.latest_image_format = {}
        self.latest_depth = None
        self.latest_depth_stamp = None
        self.latest_depth_is_encoded = False
        self.latest_depth_format = ""
        self.subscriptions = []
        self.camera_enabled = bool(args.record_camera)
        self.image_topics = {
            "color": args.record_color_topic,
            "depth": args.record_depth_topic,
        }
        self.recording_active = False
        self.episode_frames = []
        self.episode_index = 0
        self.current_episode_path = None
        self.last_sample_time = 0.0
        self.last_diag_time = 0.0
        self.start_was_pressed = False
        self.stop_was_pressed = False
        self.saved_episodes = 0
        self.saved_frames = 0

        self._subscribe(MotionReference, args.motion_reference_topic, self._motion_reference_callback)
        self._subscribe(JointState, args.inspire_left_hand_topic, self._left_hand_cmd_callback)
        self._subscribe(JointState, args.inspire_right_hand_topic, self._right_hand_cmd_callback)
        self._subscribe(JointState, args.left_hand_state_topic, self._left_hand_state_callback)
        self._subscribe(JointState, args.right_hand_state_topic, self._right_hand_state_callback)
        self._subscribe(Joy, args.controller_joy_topic, self._joy_callback)
        self._subscribe(JointState, args.joint_states_topic, self._joint_states_callback)
        self._subscribe(MotorStatusMsg, args.arm_status_topic, self._named_callback("arm_status", motor_status_snapshot))
        self._subscribe(MotorStatusMsg, args.leg_status_topic, self._named_callback("leg_status", motor_status_snapshot))
        self._subscribe(MotorStatusMsg, args.waist_status_topic, self._named_callback("waist_status", motor_status_snapshot))
        self._subscribe(MotorStatusMsg, args.head_status_topic, self._named_callback("head_status", motor_status_snapshot))
        self._subscribe(MotorStatusMsg1, args.arm_motor_status_topic, self._named_callback("arm_motor_status", motor_temperature_snapshot))
        self._subscribe(MotorStatusMsg1, args.leg_motor_status_topic, self._named_callback("leg_motor_status", motor_temperature_snapshot))
        self._subscribe(MotorStatusMsg1, args.waist_motor_status_topic, self._named_callback("waist_motor_status", motor_temperature_snapshot))
        self._subscribe(MotorStatusMsg1, args.head_motor_status_topic, self._named_callback("head_motor_status", motor_temperature_snapshot))
        self._subscribe(CmdSetMotorPosition, args.arm_cmd_topic, self._named_callback("arm_cmd", motor_position_command_snapshot))
        self._subscribe(CmdSetMotorPosition, args.leg_cmd_topic, self._named_callback("leg_cmd", motor_position_command_snapshot))
        self._subscribe(CmdSetMotorPosition, args.waist_cmd_topic, self._named_callback("waist_cmd", motor_position_command_snapshot))
        self._subscribe(CmdSetMotorPosition, args.head_cmd_topic, self._named_callback("head_cmd", motor_position_command_snapshot))
        sensor_qos = qos_profile_sensor_data
        self._subscribe(SensorImu, args.imu_topic, self._named_callback("imu", imu_snapshot), qos=sensor_qos)
        self._subscribe(BodyctrlImu, args.imu_status_topic, self._named_callback("imu_status", imu_snapshot), qos=sensor_qos)
        self._subscribe(WrenchStamped, args.left_force_topic, self._named_callback("left_6dof_force", wrench_snapshot), qos=sensor_qos)
        self._subscribe(WrenchStamped, args.right_force_topic, self._named_callback("right_6dof_force", wrench_snapshot), qos=sensor_qos)
        self._subscribe(WrenchStamped, args.left_hand_force_topic, self._named_callback("left_hand_force", wrench_snapshot), qos=sensor_qos)
        self._subscribe(WrenchStamped, args.right_hand_force_topic, self._named_callback("right_hand_force", wrench_snapshot), qos=sensor_qos)
        self._subscribe(TFMessage, args.tf_topic, self._named_callback("tf", tf_snapshot), qos=sensor_qos)
        self._subscribe(TFMessage, args.tf_static_topic, self._named_callback("tf_static", tf_snapshot), qos=self._static_qos())
        self._subscribe(Odometry, args.odom_topic, self._named_callback("odom", odometry_snapshot))
        self._subscribe(FloatBaseRPYZ, args.float_base_status_topic, self._named_callback("float_base_rpyz_status", float_base_rpyz_snapshot))
        self._subscribe(MotionStatus, args.motion_status_topic, self._named_callback("motion_status", motion_status_snapshot))
        self._subscribe(SbusData, args.sbus_topic, self._named_callback("sbus_event", sbus_snapshot))

        if self.camera_enabled:
            if args.record_color_topic.endswith("/compressed"):
                self._subscribe(
                    CompressedImage,
                    args.record_color_topic,
                    self._color_compressed_callback,
                    qos=qos_profile_sensor_data,
                )
            else:
                self._subscribe(
                    Image,
                    args.record_color_topic,
                    self._color_image_callback,
                    qos=qos_profile_sensor_data,
                )
            if args.record_depth_topic.endswith("/compressed"):
                self._subscribe(
                    CompressedImage,
                    args.record_depth_topic,
                    self._depth_compressed_callback,
                    qos=qos_profile_sensor_data,
                )
            else:
                self._subscribe(
                    Image,
                    args.record_depth_topic,
                    self._depth_image_callback,
                    qos=qos_profile_sensor_data,
                )

        print(
            "[bold green]TienKung rich recorder enabled[/bold green]: "
            f"B starts, Y stops; output=[cyan]{args.record_output}[/cyan], "
            f"sample_hz={args.record_sample_hz}"
        )
        if self.camera_enabled:
            print(
                "[bold yellow]Camera recording enabled[/bold yellow]: "
                f"{args.record_color_topic}, {args.record_depth_topic}. "
                "Use this only on an approved local camera host; the SDK warns "
                "against camera subscriptions from x86."
            )
        else:
            print(
                "[bold cyan]Camera recording disabled[/bold cyan]. "
                "The TienKung SDK warns that x86 camera subscriptions can "
                "consume bandwidth and affect robot communication; pass "
                "--record_camera only on an approved local camera host."
            )
        print(
            "[bold yellow]Force note[/bold yellow]: SDK documents arm six-axis force "
            "at /arm_6dof_left and /arm_6dof_right. Inspire hand state effort is "
            "recorded, but it is not labeled as calibrated hand force."
        )

    def _static_qos(self):
        if QoSProfile is None or ReliabilityPolicy is None or DurabilityPolicy is None:
            return None
        return QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

    def _subscribe(self, msg_type, topic, callback, fallback_type=None, qos=None):
        if not topic:
            return
        actual_type = msg_type if msg_type is not None else fallback_type
        if actual_type is None:
            self.node.get_logger().warning(
                f"Recorder skipped {topic}: Python message type is unavailable"
            )
            return
        subscription_qos = qos if qos is not None else 20
        subscription = self.node.create_subscription(
            actual_type,
            topic,
            callback,
            subscription_qos,
        )
        self.subscriptions.append(subscription)
        self.node.get_logger().info(
            f"Recorder subscribed: {topic} ({actual_type.__module__}.{actual_type.__name__})"
        )

    def _named_callback(self, name, converter):
        def callback(msg):
            self.latest[name] = converter(msg)
            stamp = msg_stamp(msg)
            if stamp is not None:
                self.latest_stamp[name] = stamp
        return callback

    def _motion_reference_callback(self, msg):
        self.latest["motion_reference"] = {
            "header": header_snapshot(msg),
            "body_mimic": vector(msg.body_mimic),
            "left_hand": vector(msg.left_hand),
            "right_hand": vector(msg.right_hand),
            "neck": vector(msg.neck),
        }
        self.latest_stamp["motion_reference"] = msg_stamp(msg)

    def _left_hand_cmd_callback(self, msg):
        if isinstance(msg, JointState):
            self.latest["left_hand_cmd"] = joint_state_snapshot(msg)
            self.latest_stamp["left_hand_cmd"] = msg_stamp(msg)

    def _right_hand_cmd_callback(self, msg):
        if isinstance(msg, JointState):
            self.latest["right_hand_cmd"] = joint_state_snapshot(msg)
            self.latest_stamp["right_hand_cmd"] = msg_stamp(msg)

    def _left_hand_state_callback(self, msg):
        self.latest["left_hand_state"] = joint_state_snapshot(msg)
        self.latest_stamp["left_hand_state"] = msg_stamp(msg)

    def _right_hand_state_callback(self, msg):
        self.latest["right_hand_state"] = joint_state_snapshot(msg)
        self.latest_stamp["right_hand_state"] = msg_stamp(msg)

    def _joint_states_callback(self, msg):
        self.latest["joint_states"] = joint_state_snapshot(msg)
        self.latest_stamp["joint_states"] = msg_stamp(msg)

    def _joy_callback(self, msg):
        self.latest["controller_joy"] = {
            "header": header_snapshot(msg),
            "axes": vector(msg.axes),
            "buttons": np.asarray(msg.buttons, dtype=np.int8).copy(),
        }
        self.latest_stamp["controller_joy"] = msg_stamp(msg)

    def _color_compressed_callback(self, msg):
        self.latest_images["head"] = np.frombuffer(msg.data, dtype=np.uint8).copy()
        self.latest_image_format["head"] = str(getattr(msg, "format", "compressed"))
        self.latest_stamp["color_image"] = msg_stamp(msg)

    def _depth_compressed_callback(self, msg):
        self.latest_depth = np.frombuffer(msg.data, dtype=np.uint8).copy()
        self.latest_depth_is_encoded = True
        self.latest_depth_format = str(getattr(msg, "format", "compressed"))
        self.latest_depth_stamp = msg_stamp(msg)
        self.latest_stamp["depth_image"] = self.latest_depth_stamp

    def _color_image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding=self.args.record_image_encoding)
        except Exception as exc:
            self.node.get_logger().warn(f"Failed to decode color image: {exc}")
            return
        ok, encoded = cv2.imencode(self.args.record_color_encode_ext, np.asarray(image))
        if ok:
            self.latest_images["head"] = encoded.reshape(-1).astype(np.uint8)
            self.latest_image_format["head"] = self.args.record_color_encode_ext
        self.latest_stamp["color_image"] = msg_stamp(msg)

    def _depth_image_callback(self, msg):
        try:
            depth = np.asarray(self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough"))
        except Exception as exc:
            self.node.get_logger().warn(f"Failed to decode depth image: {exc}")
            return
        self.latest_depth = depth.copy()
        self.latest_depth_is_encoded = False
        self.latest_depth_format = str(getattr(msg, "encoding", "passthrough"))
        self.latest_depth_stamp = msg_stamp(msg)
        self.latest_stamp["depth_image"] = self.latest_depth_stamp

    def _buttons_from_controller(self, controller_data):
        if controller_data is None:
            return np.zeros(4, dtype=np.int8)
        left = controller_data.get("LeftController", {})
        right = controller_data.get("RightController", {})
        return np.array([
            bool(right.get("key_one", False)),
            bool(right.get("key_two", False)),
            bool(left.get("key_one", False)),
            bool(left.get("key_two", False)),
        ], dtype=np.int8)

    def _controller_snapshot(self, controller_data):
        if controller_data is None:
            return None
        return clone(controller_data)

    def update_buttons(self, controller_data):
        buttons = self._buttons_from_controller(controller_data)
        start_pressed = bool(buttons[JOY_BUTTON_INDEX[self.args.record_start_button]])
        stop_pressed = bool(buttons[JOY_BUTTON_INDEX[self.args.record_stop_button]])
        start_just_pressed = start_pressed and not self.start_was_pressed
        stop_just_pressed = stop_pressed and not self.stop_was_pressed
        if start_just_pressed and not self.recording_active:
            self.start_episode()
        if stop_just_pressed and self.recording_active:
            self.finish_episode(f"{self.args.record_stop_button} button")
        self.start_was_pressed = start_pressed
        self.stop_was_pressed = stop_pressed

    def _next_episode_path(self):
        os.makedirs(self.args.record_output, exist_ok=True)
        indices = []
        for name in os.listdir(self.args.record_output):
            if name.endswith(".pkl") and name[:-4].isdigit():
                indices.append(int(name[:-4]))
        index = max(indices, default=0) + 1
        return index, os.path.join(self.args.record_output, f"{index:06d}.pkl")

    def start_episode(self):
        self.episode_index, self.current_episode_path = self._next_episode_path()
        self.episode_frames = []
        self.last_sample_time = 0.0
        self.recording_active = True
        print(f"[bold green]TienKung recording started[/bold green]: {self.current_episode_path}")

    def finish_episode(self, reason):
        if not self.recording_active:
            return
        episode = {
            "format": "tienkung_teleop_pkl_v1",
            "robot": "tienkung",
            "instruction": self.args.record_instruction,
            "success": self.args.record_success,
            "sample_hz": self.args.record_sample_hz,
            "camera_enabled": self.camera_enabled,
            "body_joint_names": self.body_joint_names,
            "leg_motor_ids": TIENKUNG_LEG_MOTOR_IDS,
            "topics": self.topic_manifest(),
            "frames": self.episode_frames,
        }
        with open(self.current_episode_path, "wb") as handle:
            pickle.dump(episode, handle, protocol=pickle.HIGHEST_PROTOCOL)
        self.saved_episodes += 1
        self.saved_frames += len(self.episode_frames)
        print(
            f"[bold green]TienKung episode saved[/bold green]: {self.current_episode_path} "
            f"({len(self.episode_frames)} frames, reason={reason})"
        )
        self.recording_active = False
        self.current_episode_path = None
        self.episode_frames = []

    def topic_manifest(self):
        return {
            "motion_reference": self.args.motion_reference_topic,
            "arm_status": self.args.arm_status_topic,
            "arm_cmd": self.args.arm_cmd_topic,
            "arm_motor_status": self.args.arm_motor_status_topic,
            "leg_cmd": self.args.leg_cmd_topic,
            "leg_status": self.args.leg_status_topic,
            "leg_motor_status": self.args.leg_motor_status_topic,
            "waist_cmd": self.args.waist_cmd_topic,
            "waist_status": self.args.waist_status_topic,
            "waist_motor_status": self.args.waist_motor_status_topic,
            "head_cmd": self.args.head_cmd_topic,
            "head_status": self.args.head_status_topic,
            "head_motor_status": self.args.head_motor_status_topic,
            "joint_states": self.args.joint_states_topic,
            "left_hand_cmd": self.args.inspire_left_hand_topic,
            "right_hand_cmd": self.args.inspire_right_hand_topic,
            "left_hand_state": self.args.left_hand_state_topic,
            "right_hand_state": self.args.right_hand_state_topic,
            "controller_joy": self.args.controller_joy_topic,
            "imu": self.args.imu_topic,
            "imu_status": self.args.imu_status_topic,
            "left_6dof_force": self.args.left_force_topic,
            "right_6dof_force": self.args.right_force_topic,
            "left_hand_force": self.args.left_hand_force_topic,
            "right_hand_force": self.args.right_hand_force_topic,
            "tf": self.args.tf_topic,
            "tf_static": self.args.tf_static_topic,
            "odom": self.args.odom_topic,
            "float_base_rpyz_status": self.args.float_base_status_topic,
            "motion_status": self.args.motion_status_topic,
            "sbus_event": self.args.sbus_topic,
            "color": self.args.record_color_topic,
            "depth": self.args.record_depth_topic,
        }

    def _base_pose(self):
        float_base = self.latest.get("float_base_rpyz_status")
        if float_base is not None:
            return {"source": "float_base_rpyz_status", "data": clone(float_base)}
        odom = self.latest.get("odom")
        if odom is not None:
            return {"source": "odom", "data": clone(odom)}
        transforms = []
        transforms.extend(self.latest.get("tf", []) or [])
        transforms.extend(self.latest.get("tf_static", []) or [])
        candidates = [
            item for item in transforms
            if item.get("child_frame_id") == self.args.record_base_frame
        ]
        if not candidates:
            return None
        chosen = candidates[0]
        return {
            "source": "tf",
            "parent_frame": chosen["header"]["frame_id"],
            "child_frame": chosen["child_frame_id"],
            "position_xyz": clone(chosen["translation_xyz"]),
            "orientation_xyzw": clone(chosen["rotation_xyzw"]),
            "stamp": chosen["header"]["stamp"],
        }

    def _encode_depth(self):
        if self.latest_depth is None:
            return np.empty(0, dtype=np.uint8)
        if self.latest_depth_is_encoded:
            return np.asarray(self.latest_depth, dtype=np.uint8).copy()
        depth = np.asarray(self.latest_depth)
        if depth.dtype not in (np.uint8, np.uint16):
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            return depth.copy()
        ok, encoded = cv2.imencode(self.args.record_depth_encode_ext, depth)
        return encoded.reshape(-1).astype(np.uint8) if ok else np.empty(0, dtype=np.uint8)

    def _build_frame(self, wall_time, raw_body_data, human_body_data,
                     left_hand_tracking, right_hand_tracking, headset_pose,
                     retarget_qpos, mimic_observation, controller_data):
        motion_reference = self.latest.get("motion_reference")
        if motion_reference is None:
            motion_reference = {
                "body_mimic": vector(mimic_observation),
                "left_hand": np.empty(0, dtype=np.float32),
                "right_hand": np.empty(0, dtype=np.float32),
                "neck": np.empty(0, dtype=np.float32),
            }
        return {
            "t_wall": float(wall_time),
            "t_ros": float(self.node.get_clock().now().nanoseconds) * 1e-9,
            "source_stamps": clone(self.latest_stamp),
            "teleop": {
                "published_motion_reference": clone(motion_reference),
                "controller": self._controller_snapshot(controller_data),
                "controller_joy": clone(self.latest.get("controller_joy")),
                "left_hand_command": clone(self.latest.get("left_hand_cmd")),
                "right_hand_command": clone(self.latest.get("right_hand_cmd")),
            },
            "human": {
                "body_joint_names": self.body_joint_names,
                "body_joints_pre_retarget": clone(human_body_data),
                "raw_sdk_body": clone(raw_body_data),
                "left_hand_tracking": clone(left_hand_tracking),
                "right_hand_tracking": clone(right_hand_tracking),
                "headset_pose": clone(headset_pose),
            },
            "retarget": {
                "qpos": clone(retarget_qpos),
                "mimic_observation": vector(mimic_observation),
            },
            "observation": {
                "joint_states": clone(self.latest.get("joint_states")),
                "arm_status": clone(self.latest.get("arm_status")),
                "arm_motor_status": clone(self.latest.get("arm_motor_status")),
                "leg_status": clone(self.latest.get("leg_status")),
                "leg_motor_status": clone(self.latest.get("leg_motor_status")),
                "waist_status": clone(self.latest.get("waist_status")),
                "waist_motor_status": clone(self.latest.get("waist_motor_status")),
                "head_status": clone(self.latest.get("head_status")),
                "head_motor_status": clone(self.latest.get("head_motor_status")),
                "left_hand_state": clone(self.latest.get("left_hand_state")),
                "right_hand_state": clone(self.latest.get("right_hand_state")),
                "imu": clone(self.latest.get("imu")),
                "imu_status": clone(self.latest.get("imu_status")),
                "base_pose": self._base_pose(),
                "motion_status": clone(self.latest.get("motion_status")),
                "sbus_event": clone(self.latest.get("sbus_event")),
                "left_6dof_force": clone(self.latest.get("left_6dof_force")),
                "right_6dof_force": clone(self.latest.get("right_6dof_force")),
                "hand_force": {
                    "left": clone(self.latest.get("left_hand_force"))
                    if self.latest.get("left_hand_force") is not None else clone(
                        self.latest.get("left_hand_state", {}).get("effort")
                    ) if self.latest.get("left_hand_state") else None,
                    "right": clone(self.latest.get("right_hand_force"))
                    if self.latest.get("right_hand_force") is not None else clone(
                        self.latest.get("right_hand_state", {}).get("effort")
                    ) if self.latest.get("right_hand_state") else None,
                    "meaning": (
                        "WrenchStamped hand force topic"
                        if self.latest.get("left_hand_force") is not None
                        or self.latest.get("right_hand_force") is not None
                        else "JointState.effort; not calibrated hand force"
                    ),
                },
            },
            "action": {
                "arm_command": clone(self.latest.get("arm_cmd")),
                "leg_command": clone(self.latest.get("leg_cmd")),
                "waist_command": clone(self.latest.get("waist_cmd")),
                "head_command": clone(self.latest.get("head_cmd")),
                "motion_reference": clone(motion_reference),
            },
            "sensors": {
                "images": {
                    "head": clone(self.latest_images.get("head", np.empty(0, dtype=np.uint8)))
                    if self.camera_enabled else np.empty(0, dtype=np.uint8),
                },
                "depths": {
                    "head": self._encode_depth()
                    if self.camera_enabled else np.empty(0, dtype=np.uint8),
                },
                "image_formats": {"head": self.latest_image_format.get("head", "")},
                "depth_format": self.latest_depth_format,
                "camera_enabled": self.camera_enabled,
            },
        }

    def maybe_sample(self, raw_body_data, human_body_data,
                     left_hand_tracking, right_hand_tracking, headset_pose,
                     retarget_qpos, mimic_observation, controller_data):
        self.update_buttons(controller_data)
        if not self.recording_active:
            return
        now = time.time()
        if self.last_sample_time and now - self.last_sample_time < 1.0 / self.args.record_sample_hz:
            return
        self.last_sample_time = now
        self.episode_frames.append(self._build_frame(
            now, raw_body_data, human_body_data,
            left_hand_tracking, right_hand_tracking, headset_pose,
            retarget_qpos, mimic_observation, controller_data,
        ))
        if self.args.record_print_every > 0 and len(self.episode_frames) % self.args.record_print_every == 0:
            print(
                "[bold cyan]TIENKUNG RECORDER[/bold cyan] "
                f"episode={self.episode_index}; frames={len(self.episode_frames)}; "
                f"ros_topics={len(self.latest)}; color={'yes' if 'head' in self.latest_images else 'no'}; "
                f"depth={'yes' if self.latest_depth is not None else 'no'}"
            )

    def close(self, reason="shutdown"):
        if self.recording_active:
            self.finish_episode(reason)
        print(
            f"[bold green]TienKung recorder summary[/bold green]: "
            f"episodes={self.saved_episodes}, frames={self.saved_frames}"
        )
