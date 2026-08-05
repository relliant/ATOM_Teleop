#!/usr/bin/env python3
import argparse
import os
import pickle
import time
from datetime import datetime

import cv2
import numpy as np
from rich import print

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

try:
    import rclpy
    from bodyctrl_msgs.msg import CmdSetMotorPosition, MotorStatusMsg
    from cv_bridge import CvBridge
    from sensor_msgs.msg import CompressedImage, Image, JointState, Joy
except ImportError:
    rclpy = None
    CmdSetMotorPosition = None
    MotorStatusMsg = None
    CvBridge = None
    CompressedImage = None
    Image = None
    JointState = None
    Joy = None


WALKER_ARM_MOTOR_IDS = [11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27]
HAND_NAMES = ["1", "2", "3", "4", "5", "6"]
JOY_BUTTON_INDEX = {
    "A": 0,
    "B": 1,
    "X": 2,
    "Y": 3,
}


def stamp_to_sec(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def vector_from_joint_state(msg, names):
    values = {name: value for name, value in zip(msg.name, msg.position)}
    return np.array([values.get(name, np.nan) for name in names], dtype=np.float32)


def vector_from_cmd_msg(msg, motor_ids, attr):
    values = {int(cmd.name): float(getattr(cmd, attr)) for cmd in msg.cmds}
    return np.array([values.get(motor_id, np.nan) for motor_id in motor_ids], dtype=np.float32)


def vector_from_status_msg(msg, motor_ids, attr):
    values = {int(status.name): float(getattr(status, attr)) for status in msg.status}
    return np.array([values.get(motor_id, np.nan) for motor_id in motor_ids], dtype=np.float32)


class WalkerVlaPklRecorder:
    def __init__(self, args):
        self.args = args
        self.bridge = CvBridge()
        self.node = rclpy.create_node("walker_vla_pkl_recorder")
        self.start_time = time.time()
        self.frames = []
        self.saved_frames = 0
        self.saved_episodes = 0
        self.current_episode_dir = None
        self.current_episode_frames = 0
        self.recording_active = False
        self.should_stop = False
        self.xrobot_initialized = False
        self.start_button_was_pressed = False
        self.stop_button_was_pressed = False
        self.latest_joy_buttons = []
        self.latest_joy_stamp = None
        self.last_diag_print_time = 0.0
        self.last_waiting_print_time = 0.0

        self.latest = {
            "arm_cmd": None,
            "arm_status": None,
            "joint_states": None,
            "left_hand_cmd": None,
            "right_hand_cmd": None,
            "left_hand_state": None,
            "right_hand_state": None,
            "images": {},
            "depths": {},
            "compressed_images": {},
            "compressed_depths": {},
        }
        self.latest_stamp = {}

        self.node.create_subscription(CmdSetMotorPosition, args.arm_cmd_topic, self.arm_cmd_callback, 50)
        self.node.create_subscription(MotorStatusMsg, args.arm_status_topic, self.arm_status_callback, 50)
        self.node.create_subscription(JointState, args.joint_states_topic, self.joint_states_callback, 50)
        self.node.create_subscription(JointState, args.left_hand_cmd_topic, self.left_hand_cmd_callback, 50)
        self.node.create_subscription(JointState, args.right_hand_cmd_topic, self.right_hand_cmd_callback, 50)
        self.node.create_subscription(JointState, args.left_hand_state_topic, self.left_hand_state_callback, 50)
        self.node.create_subscription(JointState, args.right_hand_state_topic, self.right_hand_state_callback, 50)
        if args.button_control and args.button_source == "joy_topic":
            self.node.create_subscription(Joy, args.controller_joy_topic, self.controller_joy_callback, 50)

        self.image_topics = []
        if args.include_images:
            self.image_topics = [topic for topic in args.image_topics if topic]
            if args.head_color_topic:
                self.image_topics.append(args.head_color_topic)
            if args.head_depth_topic:
                self.image_topics.append(args.head_depth_topic)
        self.image_topics = list(dict.fromkeys(self.image_topics))

        for topic in self.image_topics:
            msg_type = CompressedImage if self.is_compressed_topic(topic) else Image
            self.node.create_subscription(
                msg_type,
                topic,
                lambda msg, topic_name=topic: self.route_image_callback(topic_name, msg),
                5,
            )

        if args.button_control and args.button_source == "xrobot_sdk":
            self.initialize_xrobot_buttons()
        else:
            if not args.button_control:
                self.start_episode()
        self.timer = self.node.create_timer(1.0 / args.sample_hz, self.sample_frame)
        self.print_startup_summary()

    def initialize_xrobot_buttons(self):
        if xrt is None:
            raise RuntimeError(
                "Button-controlled recording requires xrobotoolkit_sdk in this Python environment. "
                "Use --no-button_control to record immediately without controller buttons."
            )
        for button in (self.args.record_start_button, self.args.record_stop_button):
            if not hasattr(xrt, f"get_{button}_button"):
                raise RuntimeError(f"xrobotoolkit_sdk does not provide get_{button}_button().")

        xrt.init()
        self.xrobot_initialized = True
        if self.args.xrobot_sdk_warmup > 0:
            time.sleep(self.args.xrobot_sdk_warmup)

        print(
            "[bold cyan]Recorder waiting for controller buttons[/bold cyan]: "
            f"[green]{self.args.record_start_button}[/green] starts recording, "
            f"[red]{self.args.record_stop_button}[/red] stops recording."
        )

    def controller_joy_callback(self, msg):
        self.latest_joy_buttons = list(msg.buttons)
        self.latest_joy_stamp = time.time()
        if len(self.latest_joy_buttons) < len(JOY_BUTTON_INDEX):
            self.node.get_logger().warn(
                f"Joy topic {self.args.controller_joy_topic} has only "
                f"{len(self.latest_joy_buttons)} buttons; expected buttons=[A, B, X, Y]."
            )

    def arm_cmd_callback(self, msg):
        self.latest["arm_cmd"] = msg
        self.latest_stamp["arm_cmd"] = stamp_to_sec(msg.header.stamp)

    def arm_status_callback(self, msg):
        self.latest["arm_status"] = msg
        self.latest_stamp["arm_status"] = stamp_to_sec(msg.header.stamp)

    def joint_states_callback(self, msg):
        self.latest["joint_states"] = msg
        self.latest_stamp["joint_states"] = stamp_to_sec(msg.header.stamp)

    def left_hand_cmd_callback(self, msg):
        self.latest["left_hand_cmd"] = msg
        self.latest_stamp["left_hand_cmd"] = stamp_to_sec(msg.header.stamp)

    def right_hand_cmd_callback(self, msg):
        self.latest["right_hand_cmd"] = msg
        self.latest_stamp["right_hand_cmd"] = stamp_to_sec(msg.header.stamp)

    def left_hand_state_callback(self, msg):
        self.latest["left_hand_state"] = msg
        self.latest_stamp["left_hand_state"] = stamp_to_sec(msg.header.stamp)

    def right_hand_state_callback(self, msg):
        self.latest["right_hand_state"] = msg
        self.latest_stamp["right_hand_state"] = stamp_to_sec(msg.header.stamp)

    def is_compressed_topic(self, topic):
        return topic.endswith("/compressed")

    def route_image_callback(self, topic, msg):
        if self.is_compressed_topic(topic):
            self.compressed_image_callback(topic, msg)
        else:
            self.image_callback(topic, msg)

    def image_callback(self, topic, msg):
        encoding = self.args.depth_image_encoding if topic == self.args.head_depth_topic else self.args.image_encoding
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
        except Exception as exc:
            self.node.get_logger().warn(f"Failed to convert image from {topic}: {exc}")
            return

        if self.args.store_images_as == "uint8":
            image = np.asarray(image)
        else:
            image = np.asarray(image).astype(np.float32)

        if topic == self.args.head_depth_topic:
            self.latest["depths"][topic] = image
        else:
            self.latest["images"][topic] = image
        self.latest_stamp[f"image:{topic}"] = stamp_to_sec(msg.header.stamp)

    def compressed_image_callback(self, topic, msg):
        data = np.frombuffer(msg.data, dtype=np.uint8).copy()
        if topic == self.args.head_depth_topic:
            self.latest["compressed_depths"][topic] = data
        else:
            self.latest["compressed_images"][topic] = data
        self.latest_stamp[f"image:{topic}"] = stamp_to_sec(msg.header.stamp)

    def print_startup_summary(self):
        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")
        print("[bold green]Walker VLA recorder subscriptions[/bold green]")
        print(f"  output: [cyan]{self.args.output}[/cyan]")
        print(f"  output_format: [cyan]{self.args.output_format}[/cyan], multi_episode={self.args.multi_episode}")
        print(f"  arm_cmd: [cyan]{self.args.arm_cmd_topic}[/cyan]")
        print(f"  arm_status: [cyan]{self.args.arm_status_topic}[/cyan]")
        print(
            f"  hand_cmd: [cyan]{self.args.left_hand_cmd_topic}[/cyan], "
            f"[cyan]{self.args.right_hand_cmd_topic}[/cyan]"
        )
        if self.args.include_images:
            print(f"  image_topics: [cyan]{self.image_topics}[/cyan]")
        else:
            print("  image_topics: [yellow]disabled[/yellow]")
        if self.args.button_control:
            print(
                "  buttons: "
                f"source=[cyan]{self.args.button_source}[/cyan], "
                f"start=[green]{self.args.record_start_button}[/green], "
                f"stop=[red]{self.args.record_stop_button}[/red]"
            )
            if self.args.button_source == "joy_topic":
                print(
                    f"  joy_topic: [cyan]{self.args.controller_joy_topic}[/cyan] "
                    "buttons=[A, B, X, Y]"
                )
        else:
            print("  buttons: [yellow]disabled; recording starts immediately[/yellow]")
        print("[bold cyan]" + "=" * 72 + "[/bold cyan]")

    def message_age(self, key):
        stamp = self.latest_stamp.get(key)
        if stamp is None:
            return None
        return max(time.time() - stamp, 0.0)

    def image_keys_summary(self):
        image_keys = sorted(self.latest["images"].keys())
        depth_keys = sorted(self.latest["depths"].keys())
        image_keys.extend(sorted(self.latest["compressed_images"].keys()))
        depth_keys.extend(sorted(self.latest["compressed_depths"].keys()))
        return image_keys, depth_keys

    def maybe_print_diag(self, force=False):
        if self.args.diag_interval <= 0:
            return
        now = time.time()
        if not force and now - self.last_diag_print_time < self.args.diag_interval:
            return
        self.last_diag_print_time = now

        start_pressed = self.get_record_button(self.args.record_start_button) if self.args.button_control else False
        stop_pressed = self.get_record_button(self.args.record_stop_button) if self.args.button_control else False
        image_keys, depth_keys = self.image_keys_summary()
        joy_age = None if self.latest_joy_stamp is None else now - self.latest_joy_stamp

        print(
            "[bold cyan]RECORDER DIAG[/bold cyan] "
            f"recording={self.recording_active}; "
            f"episode={self.current_episode_dir}; "
            f"episode_frames={self.current_episode_frames}; total_frames={self.saved_frames}; "
            f"arm_cmd={'yes' if self.latest['arm_cmd'] is not None else 'no'}; "
            f"arm_status={'yes' if self.latest['arm_status'] is not None else 'no'}; "
            f"left/right_hand_cmd="
            f"{self.latest['left_hand_cmd'] is not None}/{self.latest['right_hand_cmd'] is not None}; "
            f"images={image_keys}; depths={depth_keys}; "
            f"buttons={self.latest_joy_buttons}; "
            f"start/stop={start_pressed}/{stop_pressed}; "
            f"joy_age={joy_age if joy_age is not None else 'none'}"
        )

    def make_observation(self):
        observation = {}
        arm_status = self.latest["arm_status"]
        joint_states = self.latest["joint_states"]
        left_hand_state = self.latest["left_hand_state"]
        right_hand_state = self.latest["right_hand_state"]

        if arm_status is not None:
            observation["arm_pos"] = vector_from_status_msg(arm_status, WALKER_ARM_MOTOR_IDS, "pos")
            observation["arm_speed"] = vector_from_status_msg(arm_status, WALKER_ARM_MOTOR_IDS, "speed")
            observation["arm_current"] = vector_from_status_msg(arm_status, WALKER_ARM_MOTOR_IDS, "current")

        if joint_states is not None:
            observation["joint_state_names"] = list(joint_states.name)
            observation["joint_state_position"] = np.asarray(joint_states.position, dtype=np.float32)
            observation["joint_state_velocity"] = np.asarray(joint_states.velocity, dtype=np.float32)
            observation["joint_state_effort"] = np.asarray(joint_states.effort, dtype=np.float32)

        if left_hand_state is not None:
            observation["left_hand_pos"] = vector_from_joint_state(left_hand_state, HAND_NAMES)
        if right_hand_state is not None:
            observation["right_hand_pos"] = vector_from_joint_state(right_hand_state, HAND_NAMES)

        if self.args.include_images:
            observation["images"] = {
                topic: image.copy()
                for topic, image in self.latest["images"].items()
            }

        return observation

    def make_action(self):
        action = {}
        arm_cmd = self.latest["arm_cmd"]
        left_hand_cmd = self.latest["left_hand_cmd"]
        right_hand_cmd = self.latest["right_hand_cmd"]

        if arm_cmd is not None:
            action["arm_pos"] = vector_from_cmd_msg(arm_cmd, WALKER_ARM_MOTOR_IDS, "pos")
            action["arm_speed"] = vector_from_cmd_msg(arm_cmd, WALKER_ARM_MOTOR_IDS, "spd")
            action["arm_current"] = vector_from_cmd_msg(arm_cmd, WALKER_ARM_MOTOR_IDS, "cur")

        if left_hand_cmd is not None:
            action["left_hand_pos"] = vector_from_joint_state(left_hand_cmd, HAND_NAMES)
        if right_hand_cmd is not None:
            action["right_hand_pos"] = vector_from_joint_state(right_hand_cmd, HAND_NAMES)

        return action

    def encode_image_bytes(self, image, ext):
        if image is None:
            return np.array([], dtype=np.uint8)
        ok, encoded = cv2.imencode(ext, image)
        if not ok:
            return np.array([], dtype=np.uint8)
        return encoded.reshape(-1).astype(np.uint8)

    def get_encoded_image_bytes(self, topic, ext):
        compressed = self.latest["compressed_images"].get(topic)
        if compressed is not None:
            return compressed
        return self.encode_image_bytes(self.latest["images"].get(topic), ext)

    def get_encoded_depth_bytes(self, topic, ext):
        compressed = self.latest["compressed_depths"].get(topic)
        if compressed is not None:
            return compressed
        return self.encode_image_bytes(self.latest["depths"].get(topic), ext)

    def split_lr(self, value, width):
        if value is None:
            return np.full(width, np.nan, dtype=np.float32), np.full(width, np.nan, dtype=np.float32)
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        left = np.full(width, np.nan, dtype=np.float32)
        right = np.full(width, np.nan, dtype=np.float32)
        left[: min(width, value.size)] = value[: min(width, value.size)]
        if value.size > width:
            right[: min(width, value.size - width)] = value[width: width + min(width, value.size - width)]
        return left, right

    def build_act_pick_frame(self, frame):
        observation = frame["observation"]
        action = frame["action"]

        arm_left, arm_right = self.split_lr(observation.get("arm_pos"), 7)
        control_arm_left, control_arm_right = self.split_lr(action.get("arm_pos"), 7)
        control_arm_left = control_arm_left.astype(np.float64)
        control_arm_right = control_arm_right.astype(np.float64)

        hand_left = np.asarray(
            observation.get("left_hand_pos", np.full(6, np.nan, dtype=np.float32)),
            dtype=np.float32,
        )
        hand_right = np.asarray(
            observation.get("right_hand_pos", np.full(6, np.nan, dtype=np.float32)),
            dtype=np.float32,
        )
        control_hand_left = self.format_control_hand(action.get("left_hand_pos"))
        control_hand_right = self.format_control_hand(action.get("right_hand_pos"))

        head_color = self.get_encoded_image_bytes(
            self.args.head_color_topic,
            self.args.color_encode_ext,
        )
        head_depth = self.get_encoded_depth_bytes(
            self.args.head_depth_topic,
            self.args.depth_encode_ext,
        )

        return {
            "arm_joints": {
                "left": arm_left,
                "right": arm_right,
            },
            "hand_joints": {
                "left": hand_left,
                "right": hand_right,
            },
            "force_sensor": {
                "left": np.zeros(self.args.force_dim, dtype=np.float32).tolist(),
                "right": np.zeros(self.args.force_dim, dtype=np.float32).tolist(),
            },
            "images": {
                "head": head_color,
            },
            "depths": {
                "head": head_depth,
            },
            "control": {
                "arm": {
                    "position": {
                        "left": control_arm_left,
                        "right": control_arm_right,
                    },
                },
                "hand": {
                    "position": {
                        "left": control_hand_left,
                        "right": control_hand_right,
                    },
                },
            },
        }

    def format_control_hand(self, hand_pos):
        if hand_pos is None:
            return np.full(self.args.control_hand_width, np.nan, dtype=np.float64)
        hand_pos = np.asarray(hand_pos, dtype=np.float64).reshape(-1)
        if self.args.control_hand_width == 1:
            valid = hand_pos[np.isfinite(hand_pos)]
            if valid.size == 0:
                return np.array([np.nan], dtype=np.float64)
            return np.array([1.0 - float(np.mean(valid[:5]))], dtype=np.float64)
        values = np.full(self.args.control_hand_width, np.nan, dtype=np.float64)
        values[: min(self.args.control_hand_width, hand_pos.size)] = hand_pos[: min(self.args.control_hand_width, hand_pos.size)]
        return values

    def timestamp_filename(self, timestamp):
        return datetime.fromtimestamp(timestamp).isoformat() + ".pkl"

    def next_episode_dir(self):
        if not self.args.multi_episode:
            return self.args.output

        os.makedirs(self.args.output, exist_ok=True)
        episode_indices = []
        for name in os.listdir(self.args.output):
            path = os.path.join(self.args.output, name)
            if os.path.isdir(path) and name.isdigit():
                episode_indices.append(int(name))
            elif self.args.output_format == "episode_pkl" and name.endswith(".pkl") and name[:-4].isdigit():
                episode_indices.append(int(name[:-4]))
        next_index = max(episode_indices, default=0) + 1
        episode_name = f"{next_index:0{self.args.episode_digits}d}"
        if self.args.output_format == "episode_pkl":
            return os.path.join(self.args.output, episode_name + ".pkl")
        return os.path.join(self.args.output, episode_name)

    def start_episode(self):
        self.current_episode_dir = self.next_episode_dir()
        self.current_episode_frames = 0
        self.start_time = time.time()
        self.recording_active = True
        if self.args.output_format == "act_pick_frames":
            os.makedirs(self.current_episode_dir, exist_ok=True)
        else:
            self.frames = []
        print(
            "[bold green]Walker VLA recording started[/bold green]: "
            f"{self.current_episode_dir}"
        )

    def finish_episode(self, reason):
        if not self.recording_active:
            return
        if self.args.output_format == "episode_pkl":
            self.save_episode_pkl()
        print(
            "[bold green]Walker VLA episode saved[/bold green]: "
            f"{self.current_episode_dir} ({self.current_episode_frames} frames, reason={reason})"
        )
        self.saved_episodes += 1
        self.recording_active = False
        self.current_episode_dir = None
        self.current_episode_frames = 0
        self.frames = []

    def get_xrobot_button(self, button):
        return bool(getattr(xrt, f"get_{button}_button")())

    def get_joy_button(self, button):
        index = JOY_BUTTON_INDEX[button]
        if index >= len(self.latest_joy_buttons):
            return False
        return bool(self.latest_joy_buttons[index])

    def get_record_button(self, button):
        if self.args.button_source == "xrobot_sdk":
            return self.get_xrobot_button(button)
        return self.get_joy_button(button)

    def update_record_button_state(self):
        if not self.args.button_control:
            return

        start_pressed = self.get_record_button(self.args.record_start_button)
        stop_pressed = self.get_record_button(self.args.record_stop_button)
        start_just_pressed = start_pressed and not self.start_button_was_pressed
        stop_just_pressed = stop_pressed and not self.stop_button_was_pressed

        if start_just_pressed and not self.recording_active:
            print(
                "[bold green]Record start button detected[/bold green]: "
                f"{self.args.record_start_button}"
            )
            self.start_episode()

        if stop_just_pressed and self.recording_active:
            print(
                "[bold red]Record stop button detected[/bold red]: "
                f"{self.args.record_stop_button}"
            )
            self.finish_episode("button")
            print("[bold cyan]Recorder is waiting for the next episode start button[/bold cyan].")

        self.start_button_was_pressed = start_pressed
        self.stop_button_was_pressed = stop_pressed

    def save_act_pick_frame(self, frame):
        os.makedirs(self.current_episode_dir, exist_ok=True)
        output_path = os.path.join(self.current_episode_dir, self.timestamp_filename(frame["t_wall"]))
        with open(output_path, "wb") as f:
            pickle.dump(self.build_act_pick_frame(frame), f)
        self.saved_frames += 1
        self.current_episode_frames += 1

    def sample_frame(self):
        self.update_record_button_state()
        self.maybe_print_diag()
        if not self.recording_active:
            self.maybe_print_waiting_hint()
            return

        if self.args.require_action and self.latest["arm_cmd"] is None:
            self.maybe_print_missing_action_hint()
            return

        now_ros = self.node.get_clock().now().nanoseconds * 1e-9
        frame = {
            "t_wall": time.time(),
            "t_ros": now_ros,
            "observation": self.make_observation(),
            "action": self.make_action(),
            "source_stamps": dict(self.latest_stamp),
        }
        if self.args.output_format == "act_pick_frames":
            self.save_act_pick_frame(frame)
        else:
            self.frames.append(frame)
            self.current_episode_frames += 1

        if self.args.print_every > 0 and self.current_episode_frames % self.args.print_every == 0:
            print(
                "[bold cyan]VLA PKL recording[/bold cyan] "
                f"episode_frames={self.current_episode_frames}; total_frames={self.saved_frames}; "
                f"images={list(self.latest['images'].keys())}; "
                f"depths={list(self.latest['depths'].keys())}"
            )

    def maybe_print_waiting_hint(self):
        if not self.args.button_control or self.args.diag_interval <= 0:
            return
        now = time.time()
        if now - self.last_waiting_print_time < max(self.args.diag_interval, 1.0):
            return
        self.last_waiting_print_time = now
        if self.args.button_source == "joy_topic" and self.latest_joy_stamp is None:
            print(
                "[bold yellow]Waiting for Joy button topic[/bold yellow]: "
                f"{self.args.controller_joy_topic}. "
                "Start scripts/teleop_walker_arms.sh and check "
                "`ros2 topic echo /xrobot/controller_joy --once`."
            )
        else:
            print(
                "[bold yellow]Waiting for record start[/bold yellow]: "
                f"press {self.args.record_start_button}; "
                f"latest_buttons={self.latest_joy_buttons}"
            )

    def maybe_print_missing_action_hint(self):
        if self.args.diag_interval <= 0:
            return
        now = time.time()
        if now - self.last_waiting_print_time < max(self.args.diag_interval, 1.0):
            return
        self.last_waiting_print_time = now
        print(
            "[bold yellow]Recording is armed but no arm command has arrived[/bold yellow]: "
            f"waiting for {self.args.arm_cmd_topic}. "
            "If you want to record before teleop publishes actions, pass --no-require_action."
        )

    def save(self):
        if self.args.output_format == "act_pick_frames":
            print(
                "[bold green]Walker VLA recorder summary[/bold green]: "
                f"{self.saved_episodes} episodes, {self.saved_frames} total frame pkls under {self.args.output}"
            )
            return

        print(
            "[bold green]Walker VLA recorder summary[/bold green]: "
            f"{self.saved_episodes} episodes, {self.saved_frames} total frames under {self.args.output}"
        )

    def save_episode_pkl(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.current_episode_dir)), exist_ok=True)
        data = {
            "format": "walker_vla_pkl_v1",
            "robot": "walker",
            "instruction": self.args.instruction,
            "success": self.args.success,
            "sample_hz": self.args.sample_hz,
            "arm_motor_ids": WALKER_ARM_MOTOR_IDS,
            "hand_names": HAND_NAMES,
            "topics": {
                "arm_cmd": self.args.arm_cmd_topic,
                "arm_status": self.args.arm_status_topic,
                "joint_states": self.args.joint_states_topic,
                "left_hand_cmd": self.args.left_hand_cmd_topic,
                "right_hand_cmd": self.args.right_hand_cmd_topic,
                "left_hand_state": self.args.left_hand_state_topic,
                "right_hand_state": self.args.right_hand_state_topic,
                "images": self.image_topics,
            },
            "frames": self.frames,
        }
        with open(self.current_episode_dir, "wb") as f:
            pickle.dump(data, f)
        self.saved_frames += len(self.frames)

    def shutdown(self):
        if self.xrobot_initialized:
            try:
                xrt.close()
            except Exception:
                pass
            self.xrobot_initialized = False


def parse_args():
    parser = argparse.ArgumentParser(description="Record Walker dual-arm teleop data as VLA episode pkls.")
    parser.add_argument(
        "--output",
        required=True,
        help="Output task directory for multi-episode act_pick_frames, or a fixed episode directory/path with --no-multi_episode.",
    )
    parser.add_argument(
        "--output_format",
        choices=["act_pick_frames", "episode_pkl"],
        default="act_pick_frames",
        help="act_pick_frames writes one timestamped pkl per frame for the existing pkl-to-hdf5 converter.",
    )
    parser.add_argument("--instruction", required=True, help="Language instruction for this task.")
    parser.add_argument("--success", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to record; 0 means until Ctrl+C.")
    parser.add_argument("--sample_hz", type=float, default=20.0)
    parser.add_argument("--require_action", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument(
        "--diag_interval",
        type=float,
        default=2.0,
        help="Seconds between recorder diagnostic prints; set 0 to disable.",
    )
    parser.add_argument(
        "--multi_episode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create a new numbered episode directory under --output each time recording starts.",
    )
    parser.add_argument(
        "--episode_digits",
        type=int,
        default=6,
        help="Zero-padding width for automatically created episode directories.",
    )
    parser.add_argument(
        "--button_control",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use XRoboToolkit controller buttons to start/stop recording. Default: B starts, Y stops.",
    )
    parser.add_argument(
        "--button_source",
        choices=["joy_topic", "xrobot_sdk"],
        default="joy_topic",
        help="Read record buttons from the teleop-published Joy topic or directly from xrobotoolkit_sdk.",
    )
    parser.add_argument(
        "--controller_joy_topic",
        default="/xrobot/controller_joy",
        help="sensor_msgs/Joy topic from xrobot_teleop_to_walker_arms.py. buttons=[A, B, X, Y].",
    )
    parser.add_argument(
        "--record_start_button",
        choices=["A", "B", "X", "Y"],
        default="B",
        help="XRoboToolkit controller button used to start recording.",
    )
    parser.add_argument(
        "--record_stop_button",
        choices=["A", "B", "X", "Y"],
        default="Y",
        help="XRoboToolkit controller button used to stop recording and save.",
    )
    parser.add_argument(
        "--xrobot_sdk_warmup",
        type=float,
        default=1.0,
        help="Seconds to let XRoboToolkit SDK background threads connect before reading buttons.",
    )
    parser.add_argument("--arm_cmd_topic", default="/arm/cmd_pos")
    parser.add_argument("--arm_status_topic", default="/arm/status")
    parser.add_argument("--joint_states_topic", default="/joint_states")
    parser.add_argument("--left_hand_cmd_topic", default="/inspire_hand/ctrl/left_hand")
    parser.add_argument("--right_hand_cmd_topic", default="/inspire_hand/ctrl/right_hand")
    parser.add_argument("--left_hand_state_topic", default="/inspire_hand/state/left_hand")
    parser.add_argument("--right_hand_state_topic", default="/inspire_hand/state/right_hand")
    parser.add_argument("--image_topics", nargs="*", default=[], help="Optional extra sensor_msgs/Image topics to store.")
    parser.add_argument(
        "--head_color_topic",
        default="/camera/color/image_raw/compressed",
        help="Color image topic saved as images['head']; default is the UBT Orbbec SDK compressed color topic.",
    )
    parser.add_argument(
        "--head_depth_topic",
        default="/camera/depth/image_raw",
        help="Depth image topic saved as depths['head']; default is the UBT Orbbec SDK depth topic.",
    )
    parser.add_argument("--include_images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image_encoding", default="bgr8")
    parser.add_argument("--depth_image_encoding", default="passthrough")
    parser.add_argument("--color_encode_ext", default=".jpg")
    parser.add_argument("--depth_encode_ext", default=".png")
    parser.add_argument("--store_images_as", choices=["uint8", "float32"], default="uint8")
    parser.add_argument("--force_dim", type=int, default=6)
    parser.add_argument(
        "--control_hand_width",
        type=int,
        choices=[1, 6],
        default=1,
        help="Width of control.hand.position left/right arrays. The toolchain my_dataset pkl format uses 1.",
    )
    args = parser.parse_args()
    if args.button_control and args.record_start_button == args.record_stop_button:
        parser.error("--record_start_button and --record_stop_button must be different when --button_control is enabled.")
    return args


def main():
    args = parse_args()
    if (
        rclpy is None
        or CmdSetMotorPosition is None
        or MotorStatusMsg is None
        or JointState is None
        or CompressedImage is None
        or Image is None
        or Joy is None
    ):
        raise RuntimeError("Source the Walker ROS2 workspace and install cv_bridge before running this recorder.")

    rclpy.init(args=None)
    recorder = WalkerVlaPklRecorder(args)
    print("[bold cyan]Walker VLA PKL recorder started[/bold cyan]")
    print(f"[bold green]Instruction[/bold green]: {args.instruction}")
    if args.button_control:
        print(
            "[dim]Press "
            f"{args.record_start_button} to start recording, "
            f"{args.record_stop_button} to stop and save. Ctrl+C also saves.[/dim]"
        )
    else:
        print("[dim]Recording immediately. Press Ctrl+C to stop and save.[/dim]")

    try:
        while rclpy.ok() and not recorder.should_stop:
            if args.duration > 0 and recorder.recording_active and time.time() - recorder.start_time >= args.duration:
                recorder.finish_episode("duration")
                if not args.button_control:
                    recorder.should_stop = True
            rclpy.spin_once(recorder.node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if recorder.recording_active:
            recorder.finish_episode("shutdown")
        recorder.save()
        recorder.shutdown()
        recorder.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
