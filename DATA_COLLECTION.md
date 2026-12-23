# Teleoperation Data Collection

This document describes the data collection workflows provided by this
repository. Teleoperation startup and robot safety instructions remain in
[`TELEOP_STARTUP.md`](TELEOP_STARTUP.md).

There are two recording formats:

- Walker VLA recording: frame-level PKL files compatible with the existing
  `act_pick` and PKL-to-HDF5 toolchain.
- TienKung rich recording: one diagnostic/raw PKL file per B/Y-controlled
  episode, including the full teleoperation and robot-state stream.

## 1. Walker VLA Recording

### 1.1 Start teleoperation

The default Walker VLA recorder is intended to run together with the Walker
dual-arm teleoperation process. Start the ROS 2 workspace and teleoperation in
one terminal:

```bash
cd /path/to/WholeBodyControl-ModelEvaluation
source .venv-gmr/bin/activate
source ~/lsy_ws/Humanoid/UBitech/ros2ws/install/setup.bash
bash scripts/teleop_walker_arms.sh
```

The recorder can also read buttons directly from `xrobotoolkit_sdk` with
`--button_source xrobot_sdk`, but the default `joy_topic` mode expects the
dual-arm teleop process to publish `/xrobot/controller_joy`.

Check the button stream before recording:

```bash
ros2 topic echo /xrobot/controller_joy --once
```

The message type is `sensor_msgs/msg/Joy` and the button order is
`buttons=[A, B, X, Y]`.

### 1.2 Start the camera

Camera recording is enabled by default by the Walker recorder. Start the UBT
Orbbec SDK first when images are required.

For Gemini 330:

```bash
cd /home/nvidia/orbbec_camera_ros2
source install/setup.bash
ros2 launch orbbec_camera gemini_330_series.launch.py
```

For SLAM 330:

```bash
cd /home/nvidia/orbbec_camera_ros2
source install/setup.bash
ros2 launch orbbec_camera slam_330.launch.py
```

The default topics are:

```text
/camera/color/image_raw/compressed
/camera/depth/image_raw
```

Verify the actual topics on the robot before recording:

```bash
ros2 topic list | grep /camera
ros2 topic echo /camera/color/image_raw/compressed --once
ros2 topic echo /camera/depth/image_raw --once
```

Override them with `--head_color_topic` and `--head_depth_topic` when the
camera installation uses different names. Use `--no-include_images` when
images are not needed.

### 1.3 Start the recorder

The recorder remains alive and supports repeated episodes in the same task
directory. Press B to start an episode and Y to save it. Press B again to
start the next episode.

With camera recording:

```bash
cd /path/to/WholeBodyControl-ModelEvaluation
source .venv-gmr/bin/activate
source ~/lsy_ws/Humanoid/UBitech/ros2ws/install/setup.bash

python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_dual_arm/pkl/act_pick \
  --instruction "pick up the red block and place it into the box" \
  --sample_hz 20
```

Without camera recording:

```bash
python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_dual_arm/pkl/act_pick \
  --instruction "pick up the red block and place it into the box" \
  --no-include_images
```

Controls:

- B starts a new numbered episode directory.
- Y finishes and saves the current episode.
- Ctrl+C exits the recorder and saves an active episode.

Useful options:

```bash
# Read buttons directly from XRoboToolkit instead of the Joy topic.
python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_dual_arm/pkl/act_pick \
  --instruction "pick up the red block" \
  --button_source xrobot_sdk

# Write a single episode directory instead of numbered episode directories.
python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_dual_arm/pkl/act_pick/000001 \
  --instruction "pick up the red block" \
  --no-multi_episode

# Save one complete episode PKL instead of one PKL per frame.
python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_dual_arm/episodes \
  --output_format episode_pkl \
  --instruction "pick up the red block"
```

The recorder prints diagnostics every two seconds by default. These include
button-topic freshness, command/state arrival, and camera arrival. Set
`--diag_interval 0` to disable them or use a smaller value while debugging.

### 1.4 Walker output layout

The default `act_pick_frames` format is compatible with the training toolchain:

```text
~/vla_data/walker_dual_arm/pkl/act_pick/
  000001/
    2026-06-27T17:44:46.848703.pkl
    ...
  000002/
    ...
```

Each frame contains:

```python
{
    "arm_joints": {"left": float32[7], "right": float32[7]},
    "hand_joints": {"left": float32[6], "right": float32[6]},
    "force_sensor": {"left": float32[6], "right": float32[6]},
    "images": {"head": uint8 compressed bytes},
    "depths": {"head": uint8 encoded bytes},
    "control": {
        "arm": {"position": {"left": float64[7], "right": float64[7]}},
        "hand": {"position": {"left": float64[1], "right": float64[1]}},
    },
}
```

`force_sensor` is currently a zero placeholder for compatibility with the
existing `act_pick` schema; the Walker recorder does not subscribe to a real
force sensor topic. `control.hand.position` is a one-element close/open value
by default. Use `--control_hand_width 6` to preserve all six commanded hand
joint values.

The optional `episode_pkl` format stores one file per episode with this outer
structure:

```python
{
    "format": "walker_vla_pkl_v1",
    "robot": "walker",
    "instruction": "...",
    "success": None,
    "sample_hz": 20.0,
    "arm_motor_ids": [...],
    "hand_names": ["1", "2", "3", "4", "5", "6"],
    "topics": {...},
    "frames": [{"t_wall": ..., "t_ros": ..., "observation": {...},
                "action": {...}, "source_stamps": {...}}],
}
```

### 1.5 Walker data actually recorded

The current Walker recorder subscribes to and records:

- Action topics: `/arm/cmd_pos`, `/inspire_hand/ctrl/left_hand`, and
  `/inspire_hand/ctrl/right_hand`.
- Robot state topics: `/arm/status`, `/joint_states`,
  `/inspire_hand/state/left_hand`, and `/inspire_hand/state/right_hand`.
- Optional camera topics: `/camera/color/image_raw/compressed` and
  `/camera/depth/image_raw`.
- Episode control input from `/xrobot/controller_joy` when
  `--button_source joy_topic` is used.

It does not currently record Walker full-body policy observations or policy
actions, `/leg/status`, `/waist/status`, `/head/status`, leg/waist/head command
topics, IMU/base pose, raw XRobo/SMPL-X data, GMR qpos, or calibrated force
sensor data. Use the TienKung rich recorder below when the complete raw and
retargeted teleoperation stream is required.

### 1.6 Convert Walker PKL to HDF5

Use the existing PKL-to-HDF5 converter after collecting a task directory:

```bash
python /path/to/convert_pkl_to_hdf5.py \
  --src_root ~/vla_data/walker_dual_arm/pkl/act_pick \
  --out_root ~/vla_data/walker_dual_arm/hdf5
```

The input directory should contain the numbered episode directories created
by the default `act_pick_frames` mode.

## 2. TienKung Rich Recording

### 2.1 Start recording

TienKung recording is integrated into the real-robot teleoperation command and
is disabled unless `--record_output` is provided. Start it as follows:

```bash
cd /path/to/WholeBodyControl-ModelEvaluation
source .venv-gmr/bin/activate
source ~/lsy_ws/Humanoid/Teleoperation/WBFM_tk_ros2/install/setup.bash

bash scripts/teleop_real.sh tienkung \
  --record_output ~/vla_data/tienkung/pick_red_block \
  --record_instruction "pick up the red block and place it into the box" \
  --record_sample_hz 20
```

The recorder stays alive for repeated episodes:

- B starts a new numbered episode.
- Y saves the active episode and waits for the next B.
- Left controller X exits TienKung teleoperation.
- Ctrl+C saves an active episode before shutdown.

Output files are written as:

```text
~/vla_data/tienkung/pick_red_block/000001.pkl
~/vla_data/tienkung/pick_red_block/000002.pkl
```

### 2.2 Camera recording

Camera subscription is disabled unless `--record_camera` is passed. The
TienKung SDK documentation warns that camera subscriptions from an x86 host
can consume network bandwidth and affect ROS 2 communication and robot safety.
Keep camera recording disabled on x86 unless the camera stream is known to be
safe, or run the recorder on an approved local camera host/relay.

When it is safe to enable, use:

```bash
bash scripts/teleop_real.sh tienkung \
  --record_output ~/vla_data/tienkung/pick_red_block \
  --record_camera
```

The current defaults are:

```text
color: /camera/color/image_raw/compressed
depth: /camera/depth/image_raw
```

Verify the topics with `ros2 topic list` before overriding
`--record_color_topic` or `--record_depth_topic`. The SDK PDF documents
starting `orbbec_head.service` on the model Orin and `orbbec_waist.service` /
`orbbec_back.service` on the navigation Orin, but does not guarantee the topic
names on every installation.

### 2.3 TienKung output contents

Each episode has the outer structure:

```python
{
    "format": "tienkung_teleop_pkl_v1",
    "robot": "tienkung",
    "instruction": "...",
    "success": None,
    "sample_hz": 20.0,
    "camera_enabled": False,
    "body_joint_names": [...],
    "leg_motor_ids": [...],
    "topics": {...},
    "frames": [...],
}
```

Each frame records:

- `teleop`: published `/tienkung/motion_reference`, Inspire hand commands,
  raw controller data, and `/xrobot/controller_joy`.
- `human`: XRobo body joints before GMR, raw SDK body pose/velocity/
  acceleration/timestamps, hand tracking, and headset pose.
- `retarget`: GMR qpos and the published `body_mimic` observation.
- `observation`: `/joint_states`, arm/leg/waist/head status, official motor
  temperature status topics, both hand states, `/imu`, `/imu/status`, base
  pose, motion status, SBUS events, and arm six-axis force.
- `action`: available arm/leg/waist/head position commands and the published
  motion reference.
- `sensors`: compressed color and encoded depth when camera recording is
  enabled.

The base pose prefers the SDK floating-base topic
`/hric/robot/float_base_rpyz_status`, then falls back to `/odom` and TF. The
default TF child frame is `base_link`; override it with
`--record_base_frame` when required.

The SDK documents arm six-axis force at `/arm_6dof_left` and
`/arm_6dof_right`. A calibrated Inspire hand-force topic is not part of the
documented interface. Hand `JointState.effort` is recorded as motor effort and
is explicitly not treated as calibrated hand force. If a separate hand Wrench
topic exists, pass it with `--left_hand_force_topic` and
`--right_hand_force_topic`.

Documented interfaces useful for validation include:

```text
/leg/cmd_pos       bodyctrl_msgs/msg/CmdSetMotorPosition
/leg/status        bodyctrl_msgs/msg/MotorStatusMsg
/imu               sensor_msgs/msg/Imu
/imu/status        bodyctrl_msgs/msg/Imu
/arm_6dof_left     geometry_msgs/msg/WrenchStamped
/arm_6dof_right    geometry_msgs/msg/WrenchStamped
/hric/robot/float_base_rpyz_status  hric_msgs/msg/FloatBaseRPYZ
/hric/motion/status                 hric_msgs/msg/MotionStatus
/sbus_data/event                    bodyctrl_msgs/msg/SbusData
```

### 2.4 Validate topics before recording

```bash
ros2 topic echo /xrobot/controller_joy --once
ros2 topic echo /leg/status --once
ros2 topic echo /imu --once
ros2 topic echo /arm_6dof_left --once
ros2 topic echo /hric/robot/float_base_rpyz_status --once
ros2 topic echo /sbus_data/event --once
```

The recorder prints a progress message every `--record_print_every` frames.
Use `--record_print_every 0` to disable periodic frame logs.

## 3. Troubleshooting

### B/Y has no effect

For Walker `joy_topic` mode, keep `scripts/teleop_walker_arms.sh` running and
confirm that `/xrobot/controller_joy` publishes `buttons=[A, B, X, Y]`. For
direct SDK mode, use `--button_source xrobot_sdk` and ensure the XRoboToolkit
service and PICO connection are ready.

### The recorder saves no frames

The Walker recorder requires `/arm/cmd_pos` by default before it writes a
frame. Check the topic or pass `--no-require_action` for a diagnostic capture.
Also check that the selected camera topics exist when images are enabled.

### Camera fields are empty

Check the topic type and name. The color topic ending in `/compressed` is read
as `sensor_msgs/msg/CompressedImage`; other image topics are read as
`sensor_msgs/msg/Image`. Use `--no-include_images` when no camera is available.

### The TienKung PKL is missing a sensor

The recorder stores the latest message received at each sample time. A missing
topic, an incorrect message type, or an incompatible QoS profile results in a
`None` field rather than blocking teleoperation. Inspect the topic manifest in
the saved episode and validate the topic with `ros2 topic echo`.
