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

from deployment.configuration import configured_parser, default_config_path
from general_motion_retargeting import (
    GeneralMotionRetargeting as GMR,
    RobotMotionViewer,
    XRobotStreamer,
)
from deployment.data_utils.params import DEFAULT_HAND_POSE, DEFAULT_MIMIC_OBS
from deployment.data_utils.rot_utils import (
    euler_from_quaternion_np,
    quat_diff_np,
    quat_rotate_inverse_np,
)
from deployment.data_utils.walker_retarget import WalkerRetarget
from deployment.data_utils.walker_skeleton import WalkerSkeletonRecorder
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
        self.qpos_lowpass_alpha = float(args.qpos_lowpass_alpha)
        if not 0.0 < self.qpos_lowpass_alpha <= 1.0:
            raise ValueError("qpos_lowpass_alpha must be in (0, 1].")
        self.default_mimic_obs = DEFAULT_MIMIC_OBS[self.robot_name].astype(np.float32)
        self.streamer = None
        self.retarget = None
        self.walker_retarget = None
        self.viewer = None
        self.retarget_backend = getattr(args, "walker_retarget_backend", None) or "gmr"
        self.redis_client = None
        self.redis_pipeline = None
        self.state_machine = StateMachine(
            args.smooth,
            args.smooth_window_size,
            args.toggle_button_field,
            args.exit_button_field,
            args.trigger_combo_threshold,
        )
        self.skeleton = None
        self.publish_gmr_pose = self.robot_name == "walker" and getattr(args, "publish_gmr_pose", False)
        self.gmr_segment = None
        self.last_qpos = None
        self.filtered_qpos = None
        self.last_preview_qpos = None
        self.last_preview_human_data = None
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

    def initialize_retarget(self):
        if self.retarget_backend == "robokit":
            if self.robot_name != "walker":
                raise ValueError("RoboKit is only available for Walker simulation")
            from deployment.data_utils.walker_robokit import WalkerRoboKit

            device = self.args.robokit_device
            hold = self.args.robokit_hold_feet
            print(f"[bold cyan]Warming up Walker RoboKit[/bold cyan] ({device}, ankle XY hold={hold})")
            self.walker_retarget = WalkerRoboKit(
                self.args.actual_human_height, self.robot_spec.joint_order_policy, self.args.target_fps,
                device=device, hold_feet=hold,
            )
            return

        self.retarget = GMR(
            src_human="xrobot",
            tgt_robot=self.robot_name,
            actual_human_height=self.args.actual_human_height,
        )
        retarget_qpos_size = int(self.retarget.configuration.data.qpos.shape[0])
        expected_qpos_size = self.robot_spec.num_actions + 7
        if retarget_qpos_size != expected_qpos_size:
            raise RuntimeError(
                f"{self.robot_name} XRobot retarget model has {retarget_qpos_size} qpos values; "
                f"expected {expected_qpos_size} (floating base + {self.robot_spec.num_actions} joints)."
            )
        if self.robot_name == "walker" and getattr(self.args, "walker_gmr", False):
            self.walker_retarget = WalkerRetarget(self.retarget, self.args.actual_human_height)
            print("[bold cyan]Walker GMR enabled[/bold cyan] (ankle targets, sole alignment and crouch support)")

    def initialize(self):
        if XRobotStreamer is None:
            raise RuntimeError("XRobotStreamer is unavailable. Install xrobotoolkit_sdk in this Python environment.")

        # Compile the optional solver before opening the headset and publishing any actions.
        if self.retarget_backend == "robokit":
            self.initialize_retarget()
        if self.args.start_xrobot_service:
            self.start_xrobot_service()

        self.streamer = XRobotStreamer()
        if self.args.wait_for_xrobot_data:
            self.wait_for_xrobot_data()

        if self.retarget_backend == "gmr":
            self.initialize_retarget()
        self.redis_client = redis.Redis(
            host=self.args.redis_ip,
            port=self.args.redis_port,
            db=self.args.redis_db,
        )
        self.redis_client.ping()
        record_dir = getattr(self.args, "record_skeleton", None)
        if record_dir:
            self.skeleton = WalkerSkeletonRecorder(
                record_dir, self.streamer.body_joint_names,
                self.robot_spec.joint_order_policy, self.args.actual_human_height,
                self.args.target_fps, walker_gmr=isinstance(self.walker_retarget, WalkerRetarget),
                retarget_backend=self.retarget_backend,
                robokit_device=self.args.robokit_device if self.retarget_backend == "robokit" else "",
                robokit_hold_feet=self.args.robokit_hold_feet if self.retarget_backend == "robokit" else False,
            )
            print(f"[bold cyan]Recording Walker PICO skeleton[/bold cyan] {self.skeleton.path}")
        self.redis_pipeline = self.redis_client.pipeline()
        if self.args.preview:
            self.viewer = RobotMotionViewer(
                robot_type=self.robot_name,
                motion_fps=self.args.target_fps,
                transparent_robot=0,
            )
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
            "[bold green]Retarget qpos low-pass filter enabled[/bold green]: "
            f"alpha=[cyan]{self.qpos_lowpass_alpha:.3f}[/cyan]"
        )
        print(
            "[bold yellow]Controls[/bold yellow]: "
            f"[cyan]{describe_button_field(self.args.toggle_button_field)}[/cyan] toggles idle/teleop/pause; "
            f"[cyan]{describe_button_field(self.args.exit_button_field)}[/cyan] exits to default pose."
        )
        if self.viewer is not None:
            print(
                "[bold green]MuJoCo GMR preview enabled[/bold green]. "
                "The viewer shows the filtered pose while this process continues publishing Redis actions."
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

    def filter_qpos(self, qpos):
        """Low-pass retarget qpos before deriving the policy reference observation."""
        qpos = np.asarray(qpos).reshape(-1)
        dtype = np.float64 if qpos.dtype == np.float64 else np.float32
        qpos = qpos.astype(dtype, copy=False)
        expected_size = 7 + self.robot_spec.num_actions
        if qpos.shape[0] != expected_size:
            raise ValueError(
                f"Retarget qpos has {qpos.shape[0]} values, expected {expected_size} "
                f"for {self.robot_name}."
            )

        if self.filtered_qpos is None:
            self.filtered_qpos = qpos.copy()
            return self.filtered_qpos.copy()

        alpha = self.qpos_lowpass_alpha
        previous = self.filtered_qpos
        filtered = previous + alpha * (qpos - previous)

        # A quaternion and its negation represent the same orientation. Align
        # the sign before filtering so a harmless sign flip is not interpreted
        # as a large angular motion.
        current_quat = qpos[3:7].copy()
        if float(np.dot(current_quat, previous[3:7])) < 0.0:
            current_quat *= -1.0
        filtered[3:7] = previous[3:7] + alpha * (current_quat - previous[3:7])
        quat_norm = float(np.linalg.norm(filtered[3:7]))
        if quat_norm > 1e-8:
            filtered[3:7] /= quat_norm
        else:
            filtered[3:7] = previous[3:7]

        self.filtered_qpos = filtered.astype(dtype, copy=False)
        return self.filtered_qpos.copy()

    def get_retarget_obs(self, smplx_data):
        if smplx_data is None:
            return None

        now = time.time()
        dt = max(now - self.last_retarget_time, 1e-3)
        self.last_retarget_time = now

        if self.walker_retarget is not None:
            raw_qpos = self.walker_retarget.retarget(smplx_data)
        else:
            raw_qpos = self.retarget.retarget(smplx_data, offset_to_ground=True)
        qpos = self.filter_qpos(raw_qpos)
        self.last_preview_qpos = qpos.copy()
        self.last_preview_human_data = (
            getattr(self.retarget, "scaled_human_data", None)
            if self.retarget is not None
            else None
        )
        if self.last_qpos is None:
            retarget_obs = self.default_mimic_obs.copy()
        else:
            retarget_obs = extract_mimic_obs_whole_body(qpos, self.last_qpos, dt, self.robot_spec)
        self.last_qpos = qpos.copy()
        return retarget_obs

    def preview_step(self):
        if self.viewer is None or self.last_preview_qpos is None:
            return

        self.viewer.step(
            root_pos=self.last_preview_qpos[:3],
            root_rot=self.last_preview_qpos[3:7],
            dof_pos=self.last_preview_qpos[7:],
            human_motion_data=(
                self.last_preview_human_data if self.args.preview_show_human else None
            ),
            show_human_body_name=self.args.preview_show_human_body_name,
            human_point_scale=0.08,
            human_pos_offset=np.array([1.0, 0.0, 0.0]),
            rate_limit=False,
            follow_camera=True,
        )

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

    def queue_gmr_pose(self, stamp_ms, qpos):
        """Start a fresh coordinate frame after each hold, blend or tracking gap."""
        key = "gmr_pose_walker"
        if qpos is None:
            self.gmr_segment = None
            if self.state_machine.state == "pause":
                # The held body packet can still carry nonzero velocity and yaw rate.
                self.redis_pipeline.set(key, json.dumps([stamp_ms, "hold"]), ex=2)
            else:
                self.redis_pipeline.delete(key)
            return
        if self.gmr_segment is None:
            self.gmr_segment = time.time_ns()
        _, _, yaw = euler_from_quaternion_np(qpos[None, 3:7], scalar_first=True)
        pose = [stamp_ms, self.gmr_segment, float(qpos[0]), float(qpos[1]), float(yaw[0])]
        self.redis_pipeline.set(key, json.dumps(pose, allow_nan=False), ex=2)

    def publish_mimic_obs(self, mimic_obs, sample=None, interpolating=False, *, gmr_qpos=None):
        assert mimic_obs.shape == self.default_mimic_obs.shape
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_body"], json.dumps(mimic_obs.tolist()))
        self.redis_pipeline.set(f"action_body_{self.robot_name}_with_hands", json.dumps(mimic_obs.tolist()))
        stamp_ms = int(time.time() * 1000)
        self.redis_pipeline.set("t_action", stamp_ms)
        if self.publish_gmr_pose:
            live = self.state_machine.state == "teleop" and not interpolating
            self.queue_gmr_pose(stamp_ms, gmr_qpos if live else None)
        if self.skeleton is not None:
            # The Redis transaction carries only the local row's identity, never the skeleton.
            self.redis_pipeline.set("pico_frame_walker", self.skeleton.next_marker(stamp_ms), ex=2)
        self.redis_pipeline.execute()
        if self.skeleton is not None:
            self.skeleton.record(sample, self.state_machine.state, interpolating, mimic_obs, stamp_ms)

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
                self.publish_mimic_obs(obs.astype(np.float32), interpolating=True)
            self.sleep_to_rate(loop_start)
        self.publish_mimic_obs(self.default_mimic_obs)

    def run(self):
        try:
            self.initialize()
            self.publish_loop()
        finally:
            if self.skeleton is not None:
                self.skeleton.save()
            if self.viewer is not None:
                self.viewer.close()
                self.viewer = None

    def publish_loop(self):
        while True:
            loop_start = time.time()
            if self.skeleton is not None:
                timestamp_before = xrt.get_body_timestamp_ns()
            smplx_data, _, _, controller_data, _ = self.streamer.get_current_frame()
            sample = None
            if self.skeleton is not None:
                sample = self.skeleton.capture(self.streamer.last_raw_body_data, smplx_data, timestamp_before)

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
            self.preview_step()
            self.handle_state_transition(current_retarget_obs)
            if sample is not None and current_retarget_obs is not None:
                sample['gmr_qpos'] = self.last_qpos
                sample['retarget_obs'] = current_retarget_obs
            active = self.state_machine.state == "teleop"
            interpolating = active and self.state_machine.is_interpolating
            mimic_obs = self.select_mimic_obs(current_retarget_obs)
            self.publish_mimic_obs(
                mimic_obs.astype(np.float32), sample, interpolating,
                gmr_qpos=self.last_qpos if current_retarget_obs is not None else None,
            )
            self.maybe_print_publish_diag(smplx_data, controller_data, current_retarget_obs, mimic_obs)
            self.last_published_mimic_obs = mimic_obs.copy()
            self.maybe_print_fps()
            self.sleep_to_rate(loop_start)


def parse_args():
    parser = configured_parser(
        "Publish XRobot teleop mimic observations for sim2sim.",
        default_config_path("robot/g1/teleop.yaml"),
        required_keys=(
            "robot", "actual_human_height", "qpos_lowpass_alpha", "redis_ip", "redis_port",
            "redis_db", "target_fps", "measure_fps", "preview", "preview_show_human",
            "preview_show_human_body_name", "diag_interval", "wait_for_xrobot_data",
            "xrobot_wait_timeout", "start_xrobot_service", "xrobot_service_script",
            "smooth", "smooth_window_size", "toggle_button_field",
            "exit_button_field", "trigger_combo_threshold",
        ),
    )
    parser.add_argument("--robot", choices=["unitree_g1", "tienkung", "walker"])
    parser.add_argument(
        "--actual-human-height", "--actual_human_height",
        dest="actual_human_height",
        type=float,
        help="Operator height in metres",
    )
    parser.add_argument(
        "--qpos_lowpass_alpha", "--qpos-lowpass-alpha",
        dest="qpos_lowpass_alpha",
        type=float,
        help="One-pole low-pass alpha in (0, 1] for retarget qpos before building mimic observations.",
    )
    parser.add_argument("--redis_ip", "--redis-ip", dest="redis_ip", type=str)
    parser.add_argument("--redis_port", "--redis-port", dest="redis_port", type=int)
    parser.add_argument("--redis_db", "--redis-db", dest="redis_db", type=int)
    parser.add_argument("--target_fps", "--target-fps", dest="target_fps", type=int)
    parser.add_argument("--measure_fps", "--measure-fps", dest="measure_fps", type=int)
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        help="Open a MuJoCo viewer while continuing to publish the same teleop action to Redis.",
    )
    parser.add_argument(
        "--preview_show_human", "--preview-show-human",
        dest="preview_show_human",
        action=argparse.BooleanOptionalAction,
        help="Show the scaled XRobot human body targets in the MuJoCo preview.",
    )
    parser.add_argument(
        "--preview_show_human_body_name", "--preview-show-human-body-name",
        dest="preview_show_human_body_name",
        action=argparse.BooleanOptionalAction,
        help="Label human body targets in the MuJoCo preview.",
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--walker-retarget-backend", "--walker_retarget_backend",
        dest="walker_retarget_backend",
        choices=("gmr", "robokit"),
        help="Online IK for Walker simulation (default: gmr)",
    )
    backend.add_argument(
        "--walker-gmr", "--walker_gmr",
        dest="walker_gmr_override",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Select GMR with or without Walker ankle, sole and crouch adjustments",
    )
    parser.add_argument(
        "--robokit-device", "--robokit_device",
        dest="robokit_device_override",
        choices=("cpu", "cuda:0"),
        default=None,
        help="RoboKit Warp device (default: cpu)",
    )
    parser.add_argument(
        "--robokit-hold-feet", "--robokit_hold_feet",
        dest="robokit_hold_feet_override",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hold low, slow ankle targets in XY with RoboKit (default: disabled)",
    )
    parser.add_argument(
        "--publish-gmr-pose", "--publish_gmr_pose",
        dest="publish_gmr_pose_override",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Publish companion gmr_pose_walker [t_action, segment_id, x, y, yaw] atomically with action_body_walker",
    )
    parser.add_argument(
        "--record-skeleton", "--record_skeleton",
        dest="record_skeleton",
        nargs="?",
        const="logs/walker_pico",
        metavar="DIR",
        help="Save Walker SDK skeletons, IK poses and published actions locally (default directory: logs/walker_pico)",
    )
    args = parser.parse_args()
    # Explicit legacy switches must also override a YAML selection of RoboKit.
    if args.walker_gmr_override is not None:
        args.walker_retarget_backend = "gmr"
        args.walker_gmr = args.walker_gmr_override
    else:
        args.walker_gmr = getattr(args, "walker_gmr", False)
    if args.publish_gmr_pose_override is not None:
        if args.publish_gmr_pose_override and args.robot != "walker":
            parser.error("--publish-gmr-pose requires the Walker simulation publisher")
        args.publish_gmr_pose = args.publish_gmr_pose_override
    else:
        args.publish_gmr_pose = getattr(args, "publish_gmr_pose", False)
    if args.walker_retarget_backend not in (None, "gmr", "robokit"):
        parser.error("Unknown Walker retarget backend in config")
    if args.walker_retarget_backend and args.robot != "walker":
        parser.error("--walker-retarget-backend requires the Walker simulation publisher")
    if args.walker_retarget_backend == "robokit":
        args.walker_gmr = False
        args.robokit_device = args.robokit_device_override or getattr(args, "robokit_device", "cpu")
        if args.robokit_hold_feet_override is None:
            args.robokit_hold_feet = getattr(args, "robokit_hold_feet", False)
        else:
            args.robokit_hold_feet = args.robokit_hold_feet_override
        if args.robokit_device not in ("cpu", "cuda:0"):
            parser.error("robokit_device must be cpu or cuda:0")
        if not isinstance(args.robokit_hold_feet, bool):
            parser.error("robokit_hold_feet must be a boolean")
    elif args.robokit_device_override is not None or args.robokit_hold_feet_override is not None:
        parser.error("RoboKit options require --walker-retarget-backend robokit")
    if args.walker_gmr and args.robot != "walker":
        parser.error("--walker-gmr requires the Walker simulation publisher")
    if args.record_skeleton and args.robot != "walker":
        parser.error("--record-skeleton requires the Walker simulation publisher")
    if not np.isfinite(args.actual_human_height) or args.actual_human_height <= 0:
        parser.error("Operator height must be a positive, finite number in metres")
    if not np.isfinite(args.qpos_lowpass_alpha) or not 0.0 < float(args.qpos_lowpass_alpha) <= 1.0:
        parser.error("--qpos_lowpass_alpha must be in (0, 1]")
    return args


if __name__ == "__main__":
    XRobotTeleopToSim(parse_args()).run()
