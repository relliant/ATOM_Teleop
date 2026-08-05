#!/usr/bin/env python3
import argparse
import os
import subprocess
import time

import numpy as np
from rich import print
import xrobotoolkit_sdk as xrt
import mujoco as mj

try:
    import rclpy
    from bodyctrl_msgs.msg import CmdSetMotorPosition, SetMotorPosition
    from sensor_msgs.msg import JointState, Joy
except ImportError:
    rclpy = None
    CmdSetMotorPosition = None
    SetMotorPosition = None
    JointState = None
    Joy = None

from general_motion_retargeting import (
    GeneralMotionRetargeting as GMR,
    XRobotStreamer,
)
from deployment.robot_specs import get_robot_spec


WALKER_ARM_JOINTS = [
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
]


WALKER_ARM_MOTOR_IDS = [11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27]


UPPER_BODY_HUMAN_BODIES = {
    "Pelvis",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
}


WALKER_ARM_LIMITS = np.deg2rad(np.array([
    [-170, 170],   # 11 left shoulder pitch
    [-15, 150],    # 12 left shoulder roll
    [-170, 170],   # 13 left shoulder yaw
    [-150, 15],    # 14 left elbow pitch
    [-170, 170],   # 15 left elbow yaw
    [-45, 60],     # 16 left wrist pitch
    [-95, 75],     # 17 left wrist roll
    [-170, 170],   # 21 right shoulder pitch
    [-150, 15],    # 22 right shoulder roll
    [-170, 170],   # 23 right shoulder yaw
    [-150, 15],    # 24 right elbow pitch
    [-170, 170],   # 25 right elbow yaw
    [-45, 60],     # 26 right wrist pitch
    [-75, 95],     # 27 right wrist roll
], dtype=np.float32))


def get_trigger_value(controller_data, controller_name):
    value = controller_data.get(controller_name, {}).get("index_trig", 0.0)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.clip(arr[0], 0.0, 1.0))


def get_float_value(controller_data, controller_name, field):
    value = controller_data.get(controller_name, {}).get(field, 0.0)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(arr[0])


def get_button_value(controller_data, controller_name, field, trigger_threshold):
    left = controller_data.get("LeftController", {})
    right = controller_data.get("RightController", {})

    if field == "right_trigger":
        return get_trigger_value(controller_data, "RightController") > trigger_threshold
    if field == "left_trigger":
        return get_trigger_value(controller_data, "LeftController") > trigger_threshold
    if field == "right_grip":
        grip = np.asarray(right.get("grip", 0.0), dtype=np.float32).reshape(-1)
        grip_value = float(grip[0]) if grip.size else 0.0
        return grip_value > trigger_threshold
    if field == "left_grip":
        grip = np.asarray(left.get("grip", 0.0), dtype=np.float32).reshape(-1)
        grip_value = float(grip[0]) if grip.size else 0.0
        return grip_value > trigger_threshold
    if field == "left_menu_right_trigger":
        return bool(left.get("menu_button", False)) and get_trigger_value(controller_data, "RightController") > trigger_threshold
    if field == "left_menu_left_trigger":
        return bool(left.get("menu_button", False)) and get_trigger_value(controller_data, "LeftController") > trigger_threshold
    if field == "right_menu_right_trigger":
        return bool(right.get("menu_button", False)) and get_trigger_value(controller_data, "RightController") > trigger_threshold
    if field == "left_menu_right_grip":
        grip = np.asarray(right.get("grip", 0.0), dtype=np.float32).reshape(-1)
        grip_value = float(grip[0]) if grip.size else 0.0
        return bool(left.get("menu_button", False)) and grip_value > trigger_threshold

    return bool(controller_data.get(controller_name, {}).get(field, False))


def describe_button_field(field):
    descriptions = {
        "key_one": "key_one",
        "key_two": "key_two",
        "axis_click": "axis_click",
        "menu_button": "menu_button",
        "right_trigger": "Right trigger",
        "left_trigger": "Left trigger",
        "right_grip": "Right grip",
        "left_grip": "Left grip",
        "left_menu_right_trigger": "Left menu + Right trigger",
        "left_menu_left_trigger": "Left menu + Left trigger",
        "right_menu_right_trigger": "Right menu + Right trigger",
        "left_menu_right_grip": "Left menu + Right grip",
    }
    return descriptions.get(field, field)


def clip_arm_qpos(arm_qpos):
    return np.clip(arm_qpos, WALKER_ARM_LIMITS[:, 0], WALKER_ARM_LIMITS[:, 1]).astype(np.float32)


def rate_limit(prev_qpos, target_qpos, max_step):
    if prev_qpos is None:
        return target_qpos
    delta = np.clip(target_qpos - prev_qpos, -max_step, max_step)
    return (prev_qpos + delta).astype(np.float32)


def interpolate_pose(start_pose, end_pose, alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blend = alpha * alpha * alpha * (10.0 - 15.0 * alpha + 6.0 * alpha * alpha)
    return (start_pose + (end_pose - start_pose) * blend).astype(np.float32)


def build_inspire_hand_position(close_ratio, thumb_rotation):
    close_ratio = float(np.clip(close_ratio, 0.0, 1.0))
    open_ratio = 1.0 - close_ratio
    return np.array([
        open_ratio,      # 1 little finger
        open_ratio,      # 2 ring finger
        open_ratio,      # 3 middle finger
        open_ratio,      # 4 index finger
        open_ratio,      # 5 thumb bend
        thumb_rotation,  # 6 thumb rotation; keep fixed by default to avoid collisions
    ], dtype=np.float32)


def filter_retarget_tasks(retargeter, scope):
    if scope == "full_body":
        return

    retargeter.tasks1 = [
        task
        for body_name, task in retargeter.human_body_to_task1.items()
        if body_name in UPPER_BODY_HUMAN_BODIES
    ]
    retargeter.tasks2 = [
        task
        for body_name, task in retargeter.human_body_to_task2.items()
        if body_name in UPPER_BODY_HUMAN_BODIES
    ]
    print(
        "[bold cyan]Retarget task scope[/bold cyan]: "
        f"[green]{scope}[/green] "
        f"(tasks1={len(retargeter.tasks1)}, tasks2={len(retargeter.tasks2)})"
    )


class StateMachine:
    def __init__(self, toggle_button_field, exit_button_field, trigger_combo_threshold):
        self.state = "idle"
        self.previous_state = "idle"
        self.toggle_button_field = toggle_button_field
        self.exit_button_field = exit_button_field
        self.trigger_combo_threshold = trigger_combo_threshold
        self.toggle_was_pressed = False
        self.exit_was_pressed = False

    def update(self, controller_data):
        self.previous_state = self.state
        toggle_current = get_button_value(
            controller_data,
            "RightController",
            self.toggle_button_field,
            self.trigger_combo_threshold,
        )
        exit_current = get_button_value(
            controller_data,
            "LeftController",
            self.exit_button_field,
            self.trigger_combo_threshold,
        )

        toggle_just_pressed = toggle_current and not self.toggle_was_pressed
        exit_just_pressed = exit_current and not self.exit_was_pressed

        if exit_just_pressed:
            self.state = "exit"
        elif toggle_just_pressed:
            if self.state == "idle":
                self.state = "teleop"
            elif self.state == "teleop":
                self.state = "pause"
            elif self.state == "pause":
                self.state = "teleop"

        self.toggle_was_pressed = toggle_current
        self.exit_was_pressed = exit_current

    def has_state_changed(self):
        return self.state != self.previous_state


class XRobotTeleopToWalkerArms:
    def __init__(self, args):
        self.args = args
        self.robot_spec = get_robot_spec("walker")
        self.default_arm_qpos = self.extract_default_arm_qpos()
        self.current_arm_qpos = self.default_arm_qpos.copy()
        self.last_teleop_arm_qpos = self.default_arm_qpos.copy()
        self.streamer = None
        self.retarget = None
        self.arm_qpos_indices = None
        self.ros2_node = None
        self.arm_pub = None
        self.inspire_left_hand_pub = None
        self.inspire_right_hand_pub = None
        self.controller_joy_pub = None
        self.state_machine = StateMachine(
            args.toggle_button_field,
            args.exit_button_field,
            args.trigger_combo_threshold,
        )
        self.frame_count = 0
        self.last_fps_print_time = time.time()
        self.last_diag_print_time = time.time()

    def extract_default_arm_qpos(self):
        joint_to_value = dict(zip(self.robot_spec.joint_order_policy, self.robot_spec.default_dof_pos))
        return np.array([joint_to_value[name] for name in WALKER_ARM_JOINTS], dtype=np.float32)

    def initialize(self):
        if XRobotStreamer is None:
            raise RuntimeError("XRobotStreamer is unavailable. Install xrobotoolkit_sdk in this Python environment.")
        if rclpy is None or CmdSetMotorPosition is None or SetMotorPosition is None or JointState is None or Joy is None:
            raise RuntimeError(
                "Walker arm teleop requires rclpy, bodyctrl_msgs, and sensor_msgs. "
                "Source the Walker/TienKung ROS2 workspace before launching this script."
            )

        if self.args.start_xrobot_service:
            self.start_xrobot_service()

        self.streamer = XRobotStreamer()
        if self.args.xrobot_sdk_warmup > 0:
            print(
                "[bold cyan]Waiting for XRoboToolkit SDK warmup[/bold cyan]: "
                f"{self.args.xrobot_sdk_warmup:.1f}s"
            )
            time.sleep(self.args.xrobot_sdk_warmup)
        if self.args.wait_for_xrobot_data:
            self.wait_for_xrobot_data()

        self.retarget = GMR(
            src_human="xrobot",
            tgt_robot="walker",
            actual_human_height=self.args.actual_human_height,
        )
        filter_retarget_tasks(self.retarget, self.args.retarget_scope)
        self.arm_qpos_indices = self.build_arm_qpos_indices()

        if not rclpy.ok():
            rclpy.init(args=None)
        self.ros2_node = rclpy.create_node("xrobot_teleop_to_walker_arms")
        self.arm_pub = self.ros2_node.create_publisher(CmdSetMotorPosition, self.args.arm_cmd_topic, 10)
        self.inspire_left_hand_pub = self.ros2_node.create_publisher(
            JointState,
            self.args.inspire_left_hand_topic,
            10,
        )
        self.inspire_right_hand_pub = self.ros2_node.create_publisher(
            JointState,
            self.args.inspire_right_hand_topic,
            10,
        )
        self.controller_joy_pub = self.ros2_node.create_publisher(
            Joy,
            self.args.controller_joy_topic,
            10,
        )
        self.publish_arm_pose(self.default_arm_qpos)
        self.publish_inspire_hands(0.0, 0.0)

        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")
        print(f"[bold green]Walker dual-arm teleop publisher ready[/bold green]: [cyan]{self.args.arm_cmd_topic}[/cyan]")
        print(
            "[bold green]Inspire hand trigger control enabled[/bold green]: "
            f"[cyan]{self.args.inspire_left_hand_topic}[/cyan], "
            f"[cyan]{self.args.inspire_right_hand_topic}[/cyan]"
        )
        print(
            "[bold yellow]Controls[/bold yellow]: "
            f"[cyan]{describe_button_field(self.args.toggle_button_field)}[/cyan] toggles idle/teleop/pause; "
            f"[cyan]{describe_button_field(self.args.exit_button_field)}[/cyan] exits to default arm pose; "
            "[cyan]left/right index trigger[/cyan] controls hand open-close."
        )
        print(
            "[bold yellow]Safety[/bold yellow]: publishing only arm motors "
            "[cyan]11-17, 21-27[/cyan]; legs, waist, and full-body policy are untouched."
        )
        print(
            "[bold green]Controller buttons are published[/bold green]: "
            f"[cyan]{self.args.controller_joy_topic}[/cyan] "
            "buttons=[A, B, X, Y]"
        )
        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")

    def build_arm_qpos_indices(self):
        indices = []
        for joint_name in WALKER_ARM_JOINTS:
            joint_id = mj.mj_name2id(self.retarget.model, mj.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise RuntimeError(f"Walker joint not found in MuJoCo model: {joint_name}")
            indices.append(int(self.retarget.model.jnt_qposadr[joint_id]))
        return np.array(indices, dtype=np.int64)

    def start_xrobot_service(self):
        service_script = self.args.xrobot_service_script
        if not os.path.exists(service_script):
            print(f"[bold yellow]XRobot service script not found[/bold yellow]: {service_script}")
            return
        subprocess.Popen(["bash", service_script])
        print(f"[bold green]Started XRobot service[/bold green]: {service_script}")

    def wait_for_xrobot_data(self):
        print("[bold cyan]Waiting for XRoboToolkit body data from Python SDK...[/bold cyan]")
        start_time = time.time()
        last_print_time = 0.0
        last_timestamp = None
        timestamp_changed = False

        while True:
            body_ok = bool(xrt.is_body_data_available())
            timestamp = int(xrt.get_time_stamp_ns())
            timestamp_changed = timestamp_changed or (last_timestamp is not None and timestamp != last_timestamp)
            last_timestamp = timestamp

            if body_ok:
                print("[bold green]XRoboToolkit body data ready[/bold green].")
                return

            now = time.time()
            if now - last_print_time >= 1.0:
                left_trigger = float(xrt.get_left_trigger())
                right_trigger = float(xrt.get_right_trigger())
                left_menu = bool(xrt.get_left_menu_button())
                right_menu = bool(xrt.get_right_menu_button())
                elapsed = now - start_time
                print(
                    "[bold yellow]Waiting for body data[/bold yellow] "
                    f"elapsed={elapsed:.1f}s; timestamp={timestamp}; "
                    f"timestamp_changed={timestamp_changed}; "
                    f"LT/RT={left_trigger:.2f}/{right_trigger:.2f}; "
                    f"LMenu/RMenu={left_menu}/{right_menu}"
                )
                last_print_time = now

            if self.args.xrobot_wait_timeout > 0 and now - start_time > self.args.xrobot_wait_timeout:
                try:
                    xrt.close()
                except Exception:
                    pass
                raise RuntimeError(
                    "XRoboToolkit Python SDK did not receive body data before timeout. "
                    f"Last SDK timestamp={timestamp}, timestamp_changed={timestamp_changed}. "
                    "Check that the PICO app is connected to the same local XRoboToolkit service used by xrobotoolkit_sdk."
                )

            time.sleep(0.1)

    def retarget_arm_pose(self, smplx_data):
        if smplx_data is None:
            return None
        qpos = self.retarget.retarget(smplx_data, offset_to_ground=True)
        arm_qpos = qpos[self.arm_qpos_indices].astype(np.float32)
        return clip_arm_qpos(arm_qpos)

    def select_arm_pose(self, retarget_arm_qpos):
        state = self.state_machine.state
        if state == "idle":
            return self.default_arm_qpos.copy()
        if state == "pause":
            return self.last_teleop_arm_qpos.copy()
        if state == "teleop" and retarget_arm_qpos is not None:
            self.last_teleop_arm_qpos = retarget_arm_qpos.copy()
            return retarget_arm_qpos
        return self.current_arm_qpos.copy()

    def handle_state_transition(self):
        if not self.state_machine.has_state_changed():
            return
        print(
            f"[bold magenta]Walker arm teleop state changed[/bold magenta]: "
            f"[dim]{self.state_machine.previous_state}[/dim] -> [bold]{self.state_machine.state}[/bold]"
        )
        if self.state_machine.state == "pause":
            self.last_teleop_arm_qpos = self.current_arm_qpos.copy()

    def publish_arm_pose(self, arm_qpos):
        msg = CmdSetMotorPosition()
        msg.header.stamp = self.ros2_node.get_clock().now().to_msg()
        msg.header.frame_id = "arm"

        for motor_id, pos in zip(WALKER_ARM_MOTOR_IDS, arm_qpos):
            cmd = SetMotorPosition()
            cmd.name = int(motor_id)
            cmd.pos = float(pos)
            cmd.spd = float(self.args.motor_speed)
            cmd.cur = float(self.args.motor_current)
            msg.cmds.append(cmd)

        self.arm_pub.publish(msg)
        rclpy.spin_once(self.ros2_node, timeout_sec=0.0)

    def publish_inspire_hands(self, left_close_ratio, right_close_ratio):
        stamp = self.ros2_node.get_clock().now().to_msg()
        names = ["1", "2", "3", "4", "5", "6"]

        left_msg = JointState()
        left_msg.header.stamp = stamp
        left_msg.name = names
        left_msg.position = build_inspire_hand_position(
            left_close_ratio,
            self.args.inspire_thumb_rotation,
        ).tolist()

        right_msg = JointState()
        right_msg.header.stamp = stamp
        right_msg.name = names
        right_msg.position = build_inspire_hand_position(
            right_close_ratio,
            self.args.inspire_thumb_rotation,
        ).tolist()

        self.inspire_left_hand_pub.publish(left_msg)
        self.inspire_right_hand_pub.publish(right_msg)
        rclpy.spin_once(self.ros2_node, timeout_sec=0.0)

    def publish_controller_joy(self, controller_data):
        msg = Joy()
        msg.header.stamp = self.ros2_node.get_clock().now().to_msg()
        msg.header.frame_id = "xrobot_controller"
        msg.axes = [
            get_trigger_value(controller_data, "LeftController"),
            get_trigger_value(controller_data, "RightController"),
            get_float_value(controller_data, "LeftController", "grip"),
            get_float_value(controller_data, "RightController", "grip"),
        ]
        msg.buttons = [
            int(bool(controller_data.get("RightController", {}).get("key_one", False))),  # A
            int(bool(controller_data.get("RightController", {}).get("key_two", False))),  # B
            int(bool(controller_data.get("LeftController", {}).get("key_one", False))),   # X
            int(bool(controller_data.get("LeftController", {}).get("key_two", False))),   # Y
        ]
        self.controller_joy_pub.publish(msg)
        rclpy.spin_once(self.ros2_node, timeout_sec=0.0)

    def interpolate_to_default(self):
        start_pose = self.current_arm_qpos.copy()
        start_time = time.time()
        while True:
            loop_start = time.time()
            alpha = (loop_start - start_time) / max(self.args.return_duration, 1e-3)
            pose = interpolate_pose(start_pose, self.default_arm_qpos, alpha)
            self.current_arm_qpos = pose.copy()
            self.publish_arm_pose(pose)
            if alpha >= 1.0:
                break
            self.sleep_to_rate(loop_start)

    def maybe_print_fps(self):
        if not self.args.measure_fps:
            return
        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_print_time >= 2.0:
            fps = self.frame_count / (now - self.last_fps_print_time)
            print(f"[bold blue]Walker arm teleop publish FPS[/bold blue]: [cyan]{fps:.1f}[/cyan]")
            self.frame_count = 0
            self.last_fps_print_time = now

    def maybe_print_diag(self, smplx_data, controller_data, retarget_arm_qpos, published_arm_qpos):
        if self.args.diag_interval <= 0:
            return
        now = time.time()
        if now - self.last_diag_print_time < self.args.diag_interval:
            return

        body_ok = smplx_data is not None
        controller_ok = controller_data is not None
        retarget_delta = 0.0
        if retarget_arm_qpos is not None:
            retarget_delta = float(np.linalg.norm(retarget_arm_qpos - self.default_arm_qpos))
        publish_delta = float(np.linalg.norm(published_arm_qpos - self.default_arm_qpos))
        left_trigger = get_trigger_value(controller_data or {}, "LeftController")
        right_trigger = get_trigger_value(controller_data or {}, "RightController")
        print(
            "[bold cyan]WALKER ARM DIAG[/bold cyan] "
            f"state={self.state_machine.state}; body={body_ok}; controller={controller_ok}; "
            f"retarget_delta={retarget_delta:.4f}; publish_delta={publish_delta:.4f}; "
            f"LT/RT={left_trigger:.2f}/{right_trigger:.2f}; "
            f"topic={self.args.arm_cmd_topic}"
        )
        self.last_diag_print_time = now

    def sleep_to_rate(self, loop_start):
        target_dt = 1.0 / self.args.target_fps
        elapsed = time.time() - loop_start
        if elapsed < target_dt:
            time.sleep(target_dt - elapsed)

    def run(self):
        self.initialize()
        try:
            while True:
                loop_start = time.time()
                smplx_data, _, _, controller_data, _ = self.streamer.get_current_frame()

                if controller_data is not None:
                    self.state_machine.update(controller_data)
                    self.handle_state_transition()
                    self.publish_controller_joy(controller_data)
                    self.publish_inspire_hands(
                        get_trigger_value(controller_data, "LeftController"),
                        get_trigger_value(controller_data, "RightController"),
                    )

                if self.state_machine.state == "exit":
                    print("[bold red]Exit requested[/bold red]. Interpolating Walker arms to default pose.")
                    self.interpolate_to_default()
                    self.publish_inspire_hands(0.0, 0.0)
                    break

                retarget_arm_qpos = self.retarget_arm_pose(smplx_data)
                target_arm_qpos = self.select_arm_pose(retarget_arm_qpos)
                max_step = self.args.max_joint_speed * (1.0 / self.args.target_fps)
                self.current_arm_qpos = rate_limit(self.current_arm_qpos, target_arm_qpos, max_step)
                self.current_arm_qpos = clip_arm_qpos(self.current_arm_qpos)
                self.publish_arm_pose(self.current_arm_qpos)
                self.maybe_print_diag(smplx_data, controller_data, retarget_arm_qpos, self.current_arm_qpos)
                self.maybe_print_fps()
                self.sleep_to_rate(loop_start)
        finally:
            self.shutdown()

    def shutdown(self):
        if self.ros2_node is not None:
            self.ros2_node.destroy_node()
            self.ros2_node = None
        if rclpy is not None and rclpy.ok():
            rclpy.shutdown()


def parse_args():
    parser = argparse.ArgumentParser(description="Publish XRobot retargeted Walker dual-arm position commands.")
    parser.add_argument("--actual_human_height", type=float, default=1.6)
    parser.add_argument("--target_fps", type=int, default=50)
    parser.add_argument("--measure_fps", type=int, default=0)
    parser.add_argument("--arm_cmd_topic", type=str, default="/arm/cmd_pos")
    parser.add_argument("--motor_speed", type=float, default=0.4, help="CmdSetMotorPosition spd field.")
    parser.add_argument("--motor_current", type=float, default=5.0, help="CmdSetMotorPosition cur field.")
    parser.add_argument("--max_joint_speed", type=float, default=0.8, help="Software joint speed limit in rad/s.")
    parser.add_argument("--return_duration", type=float, default=1.5)
    parser.add_argument(
        "--inspire_left_hand_topic",
        type=str,
        default="/inspire_hand/ctrl/left_hand",
        help="ROS2 JointState topic for the left Inspire hand.",
    )
    parser.add_argument(
        "--inspire_right_hand_topic",
        type=str,
        default="/inspire_hand/ctrl/right_hand",
        help="ROS2 JointState topic for the right Inspire hand.",
    )
    parser.add_argument(
        "--controller_joy_topic",
        type=str,
        default="/xrobot/controller_joy",
        help="ROS2 sensor_msgs/Joy topic used by record_walker_vla_pkl.py for B/Y episode control.",
    )
    parser.add_argument(
        "--inspire_thumb_rotation",
        type=float,
        default=0.5,
        help="Fixed Inspire hand joint-6 thumb rotation value; keep conservative to avoid collisions.",
    )
    parser.add_argument(
        "--diag_interval",
        type=float,
        default=1.0,
        help="Teleop publisher diagnostics interval in seconds; set 0 to disable.",
    )
    parser.add_argument(
        "--retarget_scope",
        choices=["upper_body", "full_body"],
        default="upper_body",
        help="Use upper-body IK tasks for Walker arm teleop, or all IK tasks for future full-body checks.",
    )
    parser.add_argument(
        "--wait_for_xrobot_data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wait until the Python SDK receives body data before publishing teleop actions.",
    )
    parser.add_argument(
        "--xrobot_wait_timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for body data; 0 waits forever. Walker real teleop defaults to waiting forever.",
    )
    parser.add_argument(
        "--xrobot_sdk_warmup",
        type=float,
        default=2.0,
        help="Seconds to let XRoboToolkit SDK background threads connect before checking body data.",
    )
    parser.add_argument(
        "--start_xrobot_service",
        action="store_true",
        help="Start the local XRoboToolkit PC service before initializing the SDK.",
    )
    parser.add_argument(
        "--xrobot_service_script",
        type=str,
        default="/opt/apps/roboticsservice/runService.sh",
        help="Path to the XRoboToolkit PC service startup script.",
    )
    parser.add_argument(
        "--toggle_button_field",
        choices=[
            "key_one",
            "key_two",
            "axis_click",
            "menu_button",
            "right_trigger",
            "left_trigger",
            "right_grip",
            "left_grip",
            "left_menu_right_trigger",
            "left_menu_left_trigger",
            "right_menu_right_trigger",
            "left_menu_right_grip",
        ],
        default="key_one",
        help="Right controller field used to toggle idle/teleop/pause.",
    )
    parser.add_argument(
        "--exit_button_field",
        choices=[
            "key_one",
            "key_two",
            "axis_click",
            "menu_button",
            "right_trigger",
            "left_trigger",
            "right_grip",
            "left_grip",
            "left_menu_right_trigger",
            "left_menu_left_trigger",
            "right_menu_right_trigger",
            "left_menu_right_grip",
        ],
        default="key_one",
        help="Left controller field used to exit.",
    )
    parser.add_argument(
        "--trigger_combo_threshold",
        type=float,
        default=0.5,
        help="Trigger/grip threshold used by combo controls.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    XRobotTeleopToWalkerArms(parse_args()).run()
