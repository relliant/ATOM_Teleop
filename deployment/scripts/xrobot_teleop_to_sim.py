#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import time

import numpy as np
import redis
from rich import print
import xrobotoolkit_sdk as xrt

from general_motion_retargeting import (
    GeneralMotionRetargeting as GMR,
    XRobotStreamer,
)
from deployment.data_utils.params import DEFAULT_HAND_POSE, DEFAULT_MIMIC_OBS
from deployment.data_utils.rot_utils import (
    euler_from_quaternion_np,
    quat_diff_np,
    quat_rotate_inverse_np,
)
from deployment.robot_specs import get_robot_spec


def extract_mimic_obs_whole_body(qpos, last_qpos, dt, robot_spec):
    """Convert retargeted robot qpos to the robot-specific whole-body mimic observation."""
    root_pos, last_root_pos = qpos[0:3], last_qpos[0:3]
    root_quat, last_root_quat = qpos[3:7], last_qpos[3:7]
    robot_joints = qpos[7:].copy()
    if robot_joints.shape[0] != robot_spec.num_actions:
        raise ValueError(
            f"Retargeted qpos has {robot_joints.shape[0]} joints, "
            f"but {robot_spec.name} expects {robot_spec.num_actions}."
        )

    base_vel = (root_pos - last_root_pos) / dt
    base_ang_vel = quat_diff_np(last_root_quat, root_quat, scalar_first=True) / dt
    roll, pitch, _ = euler_from_quaternion_np(root_quat.reshape(1, -1), scalar_first=True)
    base_vel_local = quat_rotate_inverse_np(root_quat, base_vel, scalar_first=True)
    base_ang_vel_local = quat_rotate_inverse_np(root_quat, base_ang_vel, scalar_first=True)

    mimic_obs = np.concatenate([
        base_vel_local[:2],
        root_pos[2:3],
        roll,
        pitch,
        base_ang_vel_local[2:3],
        robot_joints,
    ]).astype(np.float32)
    if mimic_obs.shape[0] != robot_spec.n_mimic_obs:
        raise ValueError(
            f"Built mimic obs has shape {mimic_obs.shape}, "
            f"but {robot_spec.name} expects ({robot_spec.n_mimic_obs},)."
        )
    return mimic_obs


def start_interpolation(state_machine, start_obs, end_obs, duration=1.0):
    state_machine.is_interpolating = True
    state_machine.interpolation_start_time = time.time()
    state_machine.interpolation_duration = duration
    state_machine.interpolation_start_obs = start_obs.copy()
    state_machine.interpolation_target_obs = end_obs.copy()


def get_interpolated_obs(state_machine):
    if not state_machine.is_interpolating:
        return None
    elapsed = time.time() - state_machine.interpolation_start_time
    progress = min(elapsed / state_machine.interpolation_duration, 1.0)
    obs = (
        state_machine.interpolation_start_obs
        + (state_machine.interpolation_target_obs - state_machine.interpolation_start_obs) * progress
    )
    if progress >= 1.0:
        state_machine.is_interpolating = False
        return state_machine.interpolation_target_obs
    return obs


def get_trigger_value(controller_data, controller_name):
    value = controller_data.get(controller_name, {}).get("index_trig", 0.0)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.clip(arr[0], 0.0, 1.0))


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


def interpolate_hand_pose(robot_name, side, close_ratio):
    hand_pose = DEFAULT_HAND_POSE[robot_name][side]
    open_pose = hand_pose["open"]
    close_pose = hand_pose["close"]
    return (open_pose + (close_pose - open_pose) * close_ratio).astype(np.float32)


class StateMachine:
    def __init__(
        self,
        enable_smooth=False,
        smooth_window_size=5,
        toggle_button_field="key_one",
        exit_button_field="key_one",
        trigger_combo_threshold=0.5,
    ):
        self.state = "idle"
        self.previous_state = "idle"
        self.right_toggle_was_pressed = False
        self.left_exit_was_pressed = False
        self.toggle_button_field = toggle_button_field
        self.exit_button_field = exit_button_field
        self.trigger_combo_threshold = trigger_combo_threshold
        self.is_interpolating = False
        self.interpolation_start_time = None
        self.interpolation_duration = 1.0
        self.interpolation_start_obs = None
        self.interpolation_target_obs = None
        self.current_mimic_obs = None
        self.last_mimic_obs = None
        self.hand_left_position = 0.0
        self.hand_right_position = 0.0
        self.enable_smooth = enable_smooth
        self.smooth_window_size = smooth_window_size
        self.smooth_history = []

    def update(self, controller_data):
        self.previous_state = self.state
        right_toggle_current = get_button_value(
            controller_data,
            "RightController",
            self.toggle_button_field,
            self.trigger_combo_threshold,
        )
        left_exit_current = get_button_value(
            controller_data,
            "LeftController",
            self.exit_button_field,
            self.trigger_combo_threshold,
        )

        right_toggle_just_pressed = right_toggle_current and not self.right_toggle_was_pressed
        left_exit_just_pressed = left_exit_current and not self.left_exit_was_pressed

        if left_exit_just_pressed:
            self.state = "exit"
        elif right_toggle_just_pressed:
            if self.state == "idle":
                self.state = "teleop"
            elif self.state == "teleop":
                self.state = "pause"
            elif self.state == "pause":
                self.state = "teleop"

        self.hand_left_position = get_trigger_value(controller_data, "LeftController")
        self.hand_right_position = get_trigger_value(controller_data, "RightController")
        self.right_toggle_was_pressed = right_toggle_current
        self.left_exit_was_pressed = left_exit_current

    def get_hand_pose(self, robot_name):
        left_pose = interpolate_hand_pose(robot_name, "left", self.hand_left_position)
        right_pose = interpolate_hand_pose(robot_name, "right", self.hand_right_position)
        return left_pose, right_pose

    def has_state_changed(self):
        return self.state != self.previous_state

    def apply_smooth(self, mimic_obs):
        if not self.enable_smooth:
            return mimic_obs
        self.smooth_history.append(mimic_obs.copy())
        if len(self.smooth_history) > self.smooth_window_size:
            self.smooth_history.pop(0)
        if len(self.smooth_history) < 2:
            return mimic_obs
        return np.mean(np.stack(self.smooth_history, axis=0), axis=0).astype(np.float32)

    def reset_smooth_history(self):
        self.smooth_history = []


class XRobotTeleopToSim:
    def __init__(self, args):
        self.args = args
        self.robot_name = args.robot
        self.robot_spec = get_robot_spec(self.robot_name)
        self.default_mimic_obs = DEFAULT_MIMIC_OBS[self.robot_name].astype(np.float32)
        self.streamer = None
        self.retarget = None
        self.redis_client = None
        self.redis_pipeline = None
        self.state_machine = StateMachine(
            args.smooth,
            args.smooth_window_size,
            args.toggle_button_field,
            args.exit_button_field,
            args.trigger_combo_threshold,
        )
        self.last_qpos = None
        self.last_retarget_time = time.time()
        self.frame_count = 0
        self.last_fps_print_time = time.time()
        self.last_diag_print_time = time.time()
        self.last_published_mimic_obs = self.default_mimic_obs.copy()
        self.hand_topics = (
            self.robot_spec.ros_topics.get("action_hand_left"),
            self.robot_spec.ros_topics.get("action_hand_right"),
        )
        self.neck_topic = self.robot_spec.ros_topics.get("action_neck")
        self.hand_with_hands_topics = (
            f"action_hand_left_{self.robot_name}_with_hands",
            f"action_hand_right_{self.robot_name}_with_hands",
        )
        self.neck_with_hands_topic = f"action_neck_{self.robot_name}_with_hands"

    def initialize(self):
        if XRobotStreamer is None:
            raise RuntimeError("XRobotStreamer is unavailable. Install xrobotoolkit_sdk in this Python environment.")

        if self.args.start_xrobot_service:
            self.start_xrobot_service()

        self.streamer = XRobotStreamer()
        if self.args.wait_for_xrobot_data:
            self.wait_for_xrobot_data()

        self.retarget = GMR(
            src_human="xrobot",
            tgt_robot=self.robot_name,
            actual_human_height=self.args.actual_human_height,
        )
        self.redis_client = redis.Redis(host=self.args.redis_ip, port=6379, db=self.args.redis_db)
        self.redis_client.ping()
        self.redis_pipeline = self.redis_client.pipeline()
        self.redis_client.delete(f"motion_done_{self.robot_name}")
        self.publish_mimic_obs(self.default_mimic_obs)
        self.publish_hand_pose(*self.state_machine.get_hand_pose(self.robot_name))

        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")
        print(f"[bold green]XRobot teleop publisher ready[/bold green]: [cyan]{self.robot_spec.ros_topics['action_body']}[/cyan]")
        if self.robot_name == "unitree_g1":
            print(
                "[bold green]Trigger hand control enabled[/bold green]: "
                f"[cyan]{self.hand_with_hands_topics[0]}[/cyan], [cyan]{self.hand_with_hands_topics[1]}[/cyan]"
            )
        else:
            print(
                "[bold green]Auxiliary action topics enabled[/bold green]: "
                f"[cyan]{self.hand_topics[0]}[/cyan], [cyan]{self.hand_topics[1]}[/cyan], "
                f"[cyan]{self.neck_topic}[/cyan]"
            )
        print(
            "[bold yellow]Controls[/bold yellow]: "
            f"[cyan]{describe_button_field(self.args.toggle_button_field)}[/cyan] toggles idle/teleop/pause; "
            f"[cyan]{describe_button_field(self.args.exit_button_field)}[/cyan] exits to default pose."
        )
        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")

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
                    "The PC GUI may show a skeleton, but this Python process is still seeing body=False. "
                    "Check that the PICO app is connected to the same local XRoboToolkit service used by xrobotoolkit_sdk, "
                    "or try restarting the PC service before launching teleop."
                )

            time.sleep(0.1)

    def get_retarget_obs(self, smplx_data):
        if smplx_data is None:
            return None

        now = time.time()
        dt = max(now - self.last_retarget_time, 1e-3)
        self.last_retarget_time = now

        qpos = self.retarget.retarget(smplx_data, offset_to_ground=True)
        if self.last_qpos is None:
            retarget_obs = self.default_mimic_obs.copy()
        else:
            retarget_obs = extract_mimic_obs_whole_body(qpos, self.last_qpos, dt, self.robot_spec)
        self.last_qpos = qpos.copy()
        return retarget_obs

    def handle_state_transition(self, current_retarget_obs):
        if not self.state_machine.has_state_changed():
            return

        previous_state = self.state_machine.previous_state
        current_state = self.state_machine.state
        print(f"[bold magenta]Teleop state changed[/bold magenta]: [dim]{previous_state}[/dim] -> [bold]{current_state}[/bold]")

        if current_state == "teleop":
            self.state_machine.reset_smooth_history()
            if current_retarget_obs is None:
                return
            if previous_state == "idle":
                start_interpolation(self.state_machine, self.default_mimic_obs, current_retarget_obs)
            elif previous_state == "pause" and self.state_machine.last_mimic_obs is not None:
                start_interpolation(self.state_machine, self.state_machine.last_mimic_obs, current_retarget_obs)
        elif current_state == "pause" and self.state_machine.current_mimic_obs is not None:
            self.state_machine.last_mimic_obs = self.state_machine.current_mimic_obs.copy()

    def select_mimic_obs(self, current_retarget_obs):
        state = self.state_machine.state
        if state == "idle":
            return self.default_mimic_obs.copy()
        if state == "pause":
            if self.state_machine.last_mimic_obs is not None:
                return self.state_machine.last_mimic_obs.copy()
            return self.default_mimic_obs.copy()
        if state == "teleop":
            if self.state_machine.is_interpolating:
                obs = get_interpolated_obs(self.state_machine)
                if obs is not None:
                    self.state_machine.current_mimic_obs = obs.copy()
                    return obs
            if current_retarget_obs is not None:
                obs = self.state_machine.apply_smooth(current_retarget_obs)
                self.state_machine.current_mimic_obs = obs.copy()
                return obs
        return self.default_mimic_obs.copy()

    def publish_mimic_obs(self, mimic_obs):
        assert mimic_obs.shape == self.default_mimic_obs.shape
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_body"], json.dumps(mimic_obs.tolist()))
        self.redis_pipeline.set(f"action_body_{self.robot_name}_with_hands", json.dumps(mimic_obs.tolist()))
        self.redis_pipeline.set("t_action", int(time.time() * 1000))
        self.redis_pipeline.execute()

    def publish_hand_pose(self, left_hand_pose, right_hand_pose):
        left_topic, right_topic = self.hand_topics
        if left_topic and right_topic:
            self.redis_pipeline.set(left_topic, json.dumps(left_hand_pose.tolist()))
            self.redis_pipeline.set(right_topic, json.dumps(right_hand_pose.tolist()))
        if self.neck_topic:
            self.redis_pipeline.set(self.neck_topic, json.dumps(np.zeros(2, dtype=np.float32).tolist()))
        left_with_hands_topic, right_with_hands_topic = self.hand_with_hands_topics
        self.redis_pipeline.set(left_with_hands_topic, json.dumps(left_hand_pose.tolist()))
        self.redis_pipeline.set(right_with_hands_topic, json.dumps(right_hand_pose.tolist()))
        self.redis_pipeline.set(self.neck_with_hands_topic, json.dumps(np.zeros(2, dtype=np.float32).tolist()))
        self.redis_pipeline.set("t_action_hand", int(time.time() * 1000))
        self.redis_pipeline.execute()

    def publish_controller_data(self, controller_data):
        if controller_data is not None:
            self.redis_client.set("controller_data", json.dumps(controller_data))

    def maybe_print_fps(self):
        if not self.args.measure_fps:
            return
        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_print_time >= 2.0:
            fps = self.frame_count / (now - self.last_fps_print_time)
            print(f"[bold blue]Teleop publish FPS[/bold blue]: [cyan]{fps:.1f}[/cyan]")
            self.frame_count = 0
            self.last_fps_print_time = now

    def maybe_print_publish_diag(self, smplx_data, controller_data, current_retarget_obs, mimic_obs):
        if self.args.diag_interval <= 0:
            return
        now = time.time()
        if now - self.last_diag_print_time < self.args.diag_interval:
            return

        body_ok = smplx_data is not None
        controller_ok = controller_data is not None
        retarget_delta = 0.0
        if current_retarget_obs is not None:
            retarget_delta = float(np.linalg.norm(current_retarget_obs - self.default_mimic_obs))
        publish_delta = float(np.linalg.norm(mimic_obs - self.default_mimic_obs))
        publish_step_delta = float(np.linalg.norm(mimic_obs - self.last_published_mimic_obs))
        left_trigger = get_trigger_value(controller_data or {}, "LeftController")
        right_trigger = get_trigger_value(controller_data or {}, "RightController")
        left_menu = bool((controller_data or {}).get("LeftController", {}).get("menu_button", False))
        right_menu = bool((controller_data or {}).get("RightController", {}).get("menu_button", False))

        print(
            "[bold cyan]TELEOP DIAG[/bold cyan] "
            f"state={self.state_machine.state}; "
            f"body={body_ok}; controller={controller_ok}; "
            f"retarget_delta={retarget_delta:.4f}; "
            f"publish_delta={publish_delta:.4f}; publish_step_delta={publish_step_delta:.4f}; "
            f"LT/RT={left_trigger:.2f}/{right_trigger:.2f}; "
            f"LMenu/RMenu={left_menu}/{right_menu}; "
            f"key={self.robot_spec.ros_topics['action_body']}"
        )
        if body_ok and self.state_machine.state == "idle":
            print(
                "[bold yellow]TELEOP WARN[/bold yellow] Body data is moving through the SDK, "
                "but teleop is idle, so the publisher is intentionally sending the default pose."
            )
        elif not body_ok:
            print(
                "[bold yellow]TELEOP WARN[/bold yellow] The Python SDK has not received body data. "
                "The PC GUI can still show a skeleton if it is connected to a different/older service instance."
            )
        elif body_ok and current_retarget_obs is not None and publish_delta < 1e-4:
            print(
                "[bold yellow]TELEOP WARN[/bold yellow] Retarget data exists, "
                "but the published action is still near the default pose."
            )

        self.last_diag_print_time = now

    def sleep_to_rate(self, loop_start):
        target_dt = 1.0 / self.args.target_fps
        elapsed = time.time() - loop_start
        if elapsed < target_dt:
            time.sleep(target_dt - elapsed)

    def interpolate_to_default(self):
        if self.state_machine.current_mimic_obs is None:
            self.publish_mimic_obs(self.default_mimic_obs)
            return
        start_interpolation(self.state_machine, self.state_machine.current_mimic_obs, self.default_mimic_obs)
        while self.state_machine.is_interpolating:
            loop_start = time.time()
            obs = get_interpolated_obs(self.state_machine)
            if obs is not None:
                self.publish_mimic_obs(obs.astype(np.float32))
            self.sleep_to_rate(loop_start)
        self.publish_mimic_obs(self.default_mimic_obs)

    def run(self):
        self.initialize()
        while True:
            loop_start = time.time()
            smplx_data, _, _, controller_data, _ = self.streamer.get_current_frame()

            if controller_data is not None:
                self.state_machine.update(controller_data)
                self.publish_controller_data(controller_data)
                self.publish_hand_pose(*self.state_machine.get_hand_pose(self.robot_name))

            if self.state_machine.state == "exit":
                print("[bold red]Exit requested[/bold red]. Interpolating [cyan]action_body[/cyan] to default pose.")
                self.interpolate_to_default()
                self.state_machine.hand_left_position = 0.0
                self.state_machine.hand_right_position = 0.0
                self.publish_hand_pose(*self.state_machine.get_hand_pose(self.robot_name))
                break

            current_retarget_obs = self.get_retarget_obs(smplx_data)
            self.handle_state_transition(current_retarget_obs)
            mimic_obs = self.select_mimic_obs(current_retarget_obs)
            self.publish_mimic_obs(mimic_obs.astype(np.float32))
            self.maybe_print_publish_diag(smplx_data, controller_data, current_retarget_obs, mimic_obs)
            self.last_published_mimic_obs = mimic_obs.copy()
            self.maybe_print_fps()
            self.sleep_to_rate(loop_start)


def parse_args():
    parser = argparse.ArgumentParser(description="Publish XRobot teleop mimic observations for sim2sim.")
    parser.add_argument("--robot", choices=["unitree_g1", "tienkung"], default="unitree_g1")
    parser.add_argument("--actual_human_height", type=float, default=1.6)
    parser.add_argument("--redis_ip", type=str, default="localhost")
    parser.add_argument("--redis_db", type=int, default=0)
    parser.add_argument("--target_fps", type=int, default=100)
    parser.add_argument("--measure_fps", type=int, default=0)
    parser.add_argument(
        "--diag_interval",
        type=float,
        default=1.0,
        help="Teleop publisher diagnostics interval in seconds; set 0 to disable.",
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
        default=30.0,
        help="Seconds to wait for body data; use 0 to wait forever.",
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
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--smooth_window_size", type=int, default=5)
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
    XRobotTeleopToSim(parse_args()).run()
