# Pico/XRobot Teleoperation Startup

This guide starts Pico/XRobot teleoperation for MuJoCo sim2sim and supported real-robot paths. It currently supports:

- `g1` / `unitree_g1`
- `tienkung`
- Walker 30-DOF full-body sim2sim teleoperation
- Walker dual-arm real-robot teleoperation

## 1. Prepare The Environment

Create and activate the repository environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Install PICO SDK:

- On your PICO, install the PICO SDK from the [XRoboToolkit Unity Client releases](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/).
- On your own PC, download the [deb package for Ubuntu 22.04](https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb), or build from the [XRoboToolkit PC Service source](https://github.com/XR-Robotics/XRoboToolkit-PC-Service).

To install the deb package, use:

```bash
sudo dpkg -i XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
```

After installation, you should see `xrobotoolkit-pc-service` in your apps. Remember to start this app before teleoperation.

Install the included XRobot SDK Python binding into this environment:

```bash
python -m pip install ./XRoboToolkit-PC-Service-Pybind
```

Then return to this repository root before starting sim/teleop:

```bash
cd /path/to/ATOM_Teleop
source .venv/bin/activate
```

## 2. MuJoCo Sim2Sim Teleoperation

This path is for local MuJoCo simulation. It uses Redis to pass actions from the PICO/XRobot teleop process to sim2sim.

### 2.1 Start Redis

For local use:

```bash
redis-server
```

If Redis is already installed as a service:

```bash
sudo systemctl start redis-server
```

For multi-machine use, set the same `redis_ip`, `redis_port`, and `redis_db` in the matching
files under `deployment/configs/`.

### 2.2 Start The MuJoCo Sim

Open terminal 1:

```bash
source .venv/bin/activate
```

For G1:

```bash
bash scripts/sim2sim.sh g1 /path/to/g1_policy.onnx
```

For Tienkung:

```bash
bash scripts/sim2sim.sh tienkung /path/to/tienkung_policy.onnx
```

For Walker:

```bash
bash scripts/sim2sim.sh walker exported_policy/walker/walker_0822_small_dr.onnx
```

Walker requires a policy exported with `1477` observations and `30` actions. The repository's
sample policy is `exported_policy/walker/walker_0822_small_dr.onnx`; replace it with your own 30-DOF
Walker policy when needed. Configure its model, policy frequency, and Redis connection in
`deployment/configs/robot/walker/sim.yaml`.

The sim2sim command starts the policy consumer and MuJoCo viewer. Keep it running while the
Pico publisher is started in terminal 2. Do not pass the ONNX policy path to `teleop.sh`; that
script only publishes the retargeted body observation to Redis.

### 2.3 Start Pico/XRobot Teleoperation

Open terminal 2:

```bash
source .venv/bin/activate
```

For G1:

```bash
bash scripts/teleop.sh g1
```

For Tienkung:

```bash
bash scripts/teleop.sh tienkung
```

For Walker full-body simulation:

```bash
bash scripts/teleop.sh walker
```

Configure G1 publishing in `deployment/configs/robot/g1/teleop.yaml` and Tienkung publishing in
`deployment/configs/robot/tienkung/teleop_sim.yaml`. Walker uses the independent
`deployment/configs/robot/walker/teleop_sim.yaml`; edit the relevant file for human height, Redis,
publishing frequency, smoothing, or controller mapping.

For a **SuperMimic Walker** consumer, start its `walker-sim2sim --pico --viewer native`
entry point in the SuperMimic environment. In this repository's Python 3.10
environment, run the following command with your height in metres.

```bash
bash scripts/teleop.sh walker-supermimic --actual-human-height 1.70
```

This selects `deployment/configs/robot/walker/teleop_supermimic.yaml` and sends
36 values at 50 Hz to `127.0.0.1:6379`, DB 15. Plain `walker` keeps using DB 0.
Use one simulation consumer per database. The 730-input SuperMimic policy runs
in SuperMimic only. The publisher needs no policy file. Start XRoboToolkit PC
Service, calibrate full-body tracking and confirm `body=True` in
`deployment/scripts/diagnose_xrobot_sdk.py`. If the SDK leaves `body_ts` at
zero, check that the skeleton responds to movement in PC Service.
Right A starts, pauses and resumes tracking. Left X returns to the default
reference and exits the publisher. Close the SuperMimic viewer separately.

The `walker-supermimic` preset enables `walker_gmr` and prints `Walker GMR enabled`.
It uses ankle positions with foot orientations and keeps the operator's horizontal
pelvis displacement in metres. A missing ankle can be reconstructed using the
last measured offset in the foot frame. Without that measurement, both feet use
the original GMR targets. A small stance adjustment fades out as a foot lifts.
Deep crouches gradually favour balanced, reachable leg angles and a more upright
pelvis. The lowest cylinder on either sole is aligned with the floor after IK.
This assumes a level floor and at least one supporting foot, so it cannot reproduce
the flight phase of a jump. Only the reference changes. The simulated robot still
balances under policy control, including while the command is held.

For an original GMR comparison, exit with left X and restart only the publisher
with `--no-walker-gmr` appended to the same command. This keeps the absolute pose
channel, start and resume interpolation, and pause behaviour unchanged. The
standard `walker` preset and hardware publishers keep their existing defaults.

**Optional RoboKit online IK for Walker simulation**

Use the existing Python 3.10 `.venv` with ATOM installed in editable mode and
XRoboToolkit available. Install `uv` first. Run the setup script once from this
repository. It checks out [RoboKit](https://github.com/openrobokit/robokit) 1.1.0
at `f51a8680e23fbe2cea8e92b4a42c748f6467c3b9` in `../supermimic/th3party/robokit`.
Pass the checkout path as the first argument for a different workspace layout.
The separate environment loads the SDK from `.venv` and keeps the original
packages intact. Keep both environments on disk.

```bash
bash scripts/setup_walker_robokit.sh
source .venv-robokit/bin/activate
bash scripts/teleop.sh walker-supermimic --walker-retarget-backend robokit \
    --actual-human-height 1.65 --record-skeleton
```

Set your height in metres. Omit `--record-skeleton` to skip recording. Wait for
`XRobot teleop publisher ready` before pressing right A. Warp compiles on first
use. CPU is the default. Use `--robokit-device cuda:0` for GPU execution.
The online solver uses the Walker EI 30-joint URDF at the configured rate and
tracks the measured ankles with foot rotations. The horizontal hold for low,
slow ankle targets is off by default. Add `--robokit-hold-feet` to enable it or
`--no-robokit-hold-feet` to disable it explicitly. Both modes retain the same
pause behavior and Walker stance, crouch and sole adjustments. In 50 Hz replay,
turning the hold off reduced average horizontal error across three sessions.
The policy can still unload the first foot late or take extra steps after backing up.

Press left X before changing publishers. To return to the default Walker GMR,
activate `.venv` and use the original command above. You can also set
`walker_retarget_backend` in the SuperMimic YAML. `walker_gmr` only controls the
GMR adjustments. Explicit `--walker-gmr` or `--no-walker-gmr` selects GMR.
RoboKit initialization errors stop startup before connecting to Redis.

The dedicated SuperMimic configuration enables `publish_gmr_pose` even when
recording is off. The same Redis transaction sends `action_body_walker`,
`t_action` and `gmr_pose_walker`. The pose contains `[t_action, segment_id,
x, y, yaw]` in Unix milliseconds, integer segment ID, metres and radians. A
pause sends `[t_action, "hold"]` alongside the unchanged body command. Idle,
blending, exit and missing tracking clear the pose key. The next tracking
segment gets a fresh origin so movements during a pause do not carry over.
Restart both processes when upgrading the pose protocol. Check `redis-cli -n 15 MGET t_action
gmr_pose_walker` during active tracking and verify that both timestamps match.

**Optional synchronized PICO recording**

Start SuperMimic with `walker-sim2sim --pico --viewer native --record-proprio`.
Then use your height in metres in the publisher command below.

```bash
bash scripts/teleop.sh walker-supermimic --actual-human-height 1.70 --record-skeleton
```

Recording is off by default. `--record-skeleton [DIR]` saves one local row per
published action in `logs/walker_pico/<session_id>.npz` or the chosen directory.
Capture starts in idle and continues during pause, while the command stays held.
Press left X and wait for the save message, then close the simulation viewer or
press Ctrl+C in its terminal. A forced stop can lose the in-memory recording.

The file includes the SDK's 24 Unity poses (`raw_pose_xyzw`), velocities,
accelerations, timestamps, converted IK inputs (`human_pose_wxyz`), `gmr_qpos`,
`retarget_obs` and the actual `published_obs`. Both backends use `gmr_qpos` for
37-value IK results and `gmr_pose_walker` for the live XY and yaw packet.
`retarget_backend` is `gmr` or `robokit` (assume `gmr` for older files).
`walker_gmr` records the Walker GMR adjustments and is false for RoboKit.
For RoboKit sessions, `robokit_device` and `robokit_hold_feet` record the solver
hardware and the horizontal ankle hold setting. Check `body_valid` and
`sdk_time_consistent` before using a sample. Use `state` and `interpolating`
to identify held or blended commands. Only the session ID, zero-based row and
`t_action` are added to Redis under `pico_frame_walker`. Match each simulation
step by `pico_session_id` and `pico_frame_id`, allowing repeated or skipped rows.
Ignore `-1` IDs. Both files store the same `t_action_ms` for each matched row.

The two Walker processes communicate through these Redis keys:

- Publisher to policy server: `action_body_walker`
- Policy server to publisher/diagnostics: `state_body_walker`

The policy server validates the Walker policy shape before stepping the simulation. If your
ONNX Runtime installation has no CUDA provider, it reports the fallback and runs inference on
the CPU; this is expected and does not require changing the teleoperation command.

### 2.4 Sim Controls

- Right controller A: `idle -> teleop -> pause -> teleop`
- Left controller X: exit and interpolate back to the default pose

The sim starts from the default pose and waits for teleop updates through Redis.

### 2.5 Redis Keys

The teleop publisher writes robot-specific mimic observations:

- G1: `action_body_unitree_g1`
- Tienkung: `action_body_tienkung`
- Walker: `action_body_walker`

The sim publishes proprioceptive state:

- G1: `state_body_unitree_g1`
- Tienkung: `state_body_tienkung`
- Walker: `state_body_walker`

Both scripts also use:

- `t_action`
- `t_state`
- `motion_done_<robot>`

### 2.6 Sim Troubleshooting

If the sim robot does not move, check that sim2sim and teleop use the same Redis host and DB:

```bash
echo $REDIS_IP
echo $REDIS_DB
redis-cli -h "${REDIS_IP:-localhost}" -n "${REDIS_DB:-0}" keys '*tienkung*'
```

If the robot jumps to an old pose, clear stale Redis keys:

```bash
redis-cli -h "${REDIS_IP:-localhost}" -n "${REDIS_DB:-0}" del action_body_unitree_g1 action_body_tienkung action_body_walker
```

If Walker reports an observation/action shape error, verify that the policy has exactly `1477`
input values and `30` output values. If the publisher reports missing XRoboToolkit body data,
start the PC service, connect the Pico application to the same service, and check the SDK
diagnostics before retrying `bash scripts/teleop.sh walker`.

## 3. Tienkung Real-Robot Teleoperation

The real-robot path is separate from sim2sim:

- `scripts/teleop_real.sh` publishes `tienkung_interfaces/msg/MotionReference` to `/tienkung/motion_reference`.
- `scripts/teleop_real.sh` publishes Inspire hand `sensor_msgs/msg/JointState` commands to the hand topics.
- `WBFM_tk_ros2` runs the policy runner and is responsible for reading robot state and sending motor commands.

### 3.1 Prepare ROS 2 And WBFM

Build and source the ROS 2 workspace that contains `tienkung_interfaces` and `tienkung_policy_runner`:

```bash
cd ~/lsy_ws/Humanoid/Teleoperation/WBFM_tk_ros2
colcon build --symlink-install
source install/setup.bash
```

### 3.2 Start The Policy Runner

Open terminal 1 on the robot control machine and start the Tienkung policy runner:

```bash
cd ~/lsy_ws/Humanoid/Teleoperation/WBFM_tk_ros2
source install/setup.bash
ros2 launch tienkung_bringup policy_runner.launch.py \
  policy_path:=/path/to/tienkung_policy.onnx \
  manifest_path:=/path/to/tienkung_manifest.json \
  device:=cpu
```

### 3.3 Start XRoboToolkit PC Service

Open terminal 2 and start the XRoboToolkit PC service. Make sure the PICO app is connected to this machine's IP address.
```bash
cd /opt/apps/roboticsservice
./runService.sh
```

### 3.4 Start The Real Teleop Publisher

Open terminal 3 in this repository and start the real teleop publisher:

```bash
cd /path/to/ATOM_Teleop
source .venv/bin/activate
source ~/lsy_ws/Humanoid/Teleoperation/WBFM_tk_ros2/install/setup.bash
bash scripts/teleop_real.sh tienkung
```

### 3.5 Real Controls And Hand Mapping

The real teleop publisher uses the right controller A button (`key_one`) to toggle idle/teleop/pause. Press the left controller X button at any time to return the motion reference to the default pose, open both hands, and exit the teleop publisher. `exit_button_field` in the config can select an additional exit control without disabling Left X.

The left and right PICO index triggers publish `sensor_msgs/msg/JointState` to:

- `/inspire_hand/ctrl/left_hand`
- `/inspire_hand/ctrl/right_hand`

The mapping follows the Inspire hand SDK convention: `position=1.0` is fully open and `position=0.0` is fully closed. Pressing the trigger deeper closes joints 1-5. Joint 6, thumb rotation, is fixed by default to avoid collisions.

Human height, frequency, smoothing, ROS 2 topics, controller mapping, and
`inspire_thumb_rotation` are configured in
`deployment/configs/robot/tienkung/teleop_real.yaml`.

Before entering policy mode on the robot, verify that ROS 2 topics are flowing:

```bash
ros2 topic echo /tienkung/motion_reference --once
ros2 topic echo /inspire_hand/ctrl/left_hand --once
ros2 topic echo /inspire_hand/ctrl/right_hand --once
```

### 3.6 Real Troubleshooting

If real teleop starts but the real robot does not react, check the ROS 2 side first:

```bash
ros2 topic list | grep tienkung
ros2 topic hz /tienkung/motion_reference
ros2 topic echo /tienkung/control_mode --once
```

If `xrobot_teleop_to_real.py` reports that `tienkung_interfaces` is unavailable, source the WBFM workspace in the same terminal:

```bash
source ~/lsy_ws/Humanoid/Teleoperation/WBFM_tk_ros2/install/setup.bash
```

If the policy runner prints `Motion reference timed out or missing`, keep `scripts/teleop_real.sh` running and confirm that `/tienkung/motion_reference` is publishing at the expected rate.

## 4. Walker Dual-Arm Real-Robot Teleoperation

This path is only for Walker dual-arm teleoperation. It does not start the whole-body policy runner and does not command legs or waist.

- `scripts/teleop_walker_arms.sh` retargets PICO/XRobot body tracking to Walker arm joints.
- It publishes `bodyctrl_msgs/msg/CmdSetMotorPosition` to `/arm/cmd_pos`.
- It publishes Inspire hand `sensor_msgs/msg/JointState` commands to the same hand topics used by Tienkung.
- It controls only arm motors `11-17` and `21-27`.

### 4.1 Prepare ROS 2 And Body Control Messages

Source the ROS 2 workspace that provides `bodyctrl_msgs`:

```bash
source ~/lsy_ws/Humanoid/UBitech/ros2ws/install/setup.bash
```

### 4.2 Start XRoboToolkit PC Service

Start the XRoboToolkit PC service and connect the PICO app to this machine's IP address:

```bash
cd /opt/apps/roboticsservice
./runService.sh
```

### 4.3 Start Walker Dual-Arm Teleop

Open another terminal in this repository:

```bash
cd /path/to/ATOM_Teleop
source .venv/bin/activate
source ~/lsy_ws/Humanoid/UBitech/ros2ws/install/setup.bash
bash scripts/teleop_walker_arms.sh
```

The Walker teleop script waits indefinitely for XRoboToolkit body data by default. This avoids killing the SDK connection while the service/PICO stream is still warming up. Set `xrobot_wait_timeout` in `deployment/configs/robot/walker/teleop_arms.yaml` to use a finite debugging timeout.

Default controls:

- Right controller A: `idle -> teleop -> pause -> teleop`
- Left controller X: exit and interpolate both arms back to the default pose
- Left/right PICO index trigger: left/right Inspire hand open-close

Walker arm, hand, speed-limit, and SDK settings are in
`deployment/configs/robot/walker/teleop_arms.yaml`, including:

- `arm_cmd_topic`, `motor_speed`, `motor_current`, and `max_joint_speed`
- `actual_human_height` and `target_fps`
- `xrobot_wait_timeout` and `xrobot_sdk_warmup`
- Inspire hand topics and `inspire_thumb_rotation`

Before moving the real robot, check that commands are flowing:

```bash
ros2 topic echo /arm/cmd_pos --once
ros2 topic hz /arm/cmd_pos
ros2 topic echo /inspire_hand/ctrl/left_hand --once
ros2 topic echo /inspire_hand/ctrl/right_hand --once
```

### 4.4 Walker Arm Safety Notes

The command uses SDK position mode:

- topic: `/arm/cmd_pos`
- message: `bodyctrl_msgs/msg/CmdSetMotorPosition`
- fields per motor: `name`, `pos`, `spd`, `cur`

The script applies software joint limits and a per-cycle speed limiter before publishing. For
the first supported test, set conservative values such as `motor_speed: 0.2`,
`motor_current: 3.0`, and `max_joint_speed: 0.4` in the Walker arm config.

Keep the robot safely supported for the first test, and do not run another arm controller that publishes to `/arm/cmd_pos` at the same time.

Walker and Tienkung use the same Inspire hand interface: `position=1.0` is fully open and `position=0.0` is fully closed. The trigger value closes joints 1-5; joint 6, thumb rotation, is fixed by the configured `inspire_thumb_rotation`.

### 4.5 Record Walker VLA Episodes As PKL

After Walker dual-arm teleop is running, open another terminal to record VLA episodes as timestamped frame `.pkl` files. The recorder can stay alive for the whole task: press B to start a new episode, press Y to finish that episode, then press B again to collect the next episode under the same task directory.

The default output follows the same layout as the training toolchain sample dataset:

```text
data/my_dataset/pkl/act_pick/<episode_id>/<iso_timestamp>.pkl
```

For example:

```text
data/my_dataset/pkl/act_pick/595715/2026-06-27T17:44:46.848703.pkl
```

To record head camera images, start the UBT Orbbec camera SDK first. For Gemini 330:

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

The SDK default camera node is `/camera/camera`, and the recorder uses these image topics by default:

- color: `/camera/color/image_raw/compressed`
- depth: `/camera/depth/image_raw`

You can verify the camera topics before recording:

```bash
ros2 topic list | grep /camera
ros2 topic echo /camera/color/image_raw/compressed --once
ros2 topic echo /camera/depth/image_raw --once
```

Start the recorder through the quick launcher:

```bash
cd /path/to/ATOM_Teleop
source .venv/bin/activate
source ~/lsy_ws/Humanoid/UBitech/ros2ws/install/setup.bash

bash scripts/record_walker_vla.sh \
  ~/vla_data/walker_dual_arm/pkl/act_pick \
  "pick up the red block and place it into the box"
```

The launcher loads `deployment/configs/robot/walker/record_vla.yaml`. Set `include_images: false`
there to record without images. Camera topics, sample frequency, episode behavior, and ROS 2
topics are configured in the same file.

When the result is known, append an episode result override:

```bash
bash scripts/record_walker_vla.sh \
  ~/vla_data/walker_dual_arm/pkl/act_pick \
  "pick up the red block and place it into the box" \
  --success
```

The recorder waits for PICO controller buttons by default:

- B: start a new numbered episode directory and write frame `.pkl` files
- Y: stop and save the current episode, then wait for the next B press
- Ctrl+C: exit the recorder; if an episode is active, it is saved before shutdown

The B/Y buttons are read from the ROS 2 topic published by `scripts/teleop_walker_arms.sh`:

```bash
ros2 topic echo /xrobot/controller_joy --once
```

The topic is `sensor_msgs/msg/Joy` with `buttons=[A, B, X, Y]`. Keep Walker dual-arm teleop running while recording. To connect the recorder directly to XRoboToolkit instead, set `button_source: xrobot_sdk` in its config.

The recorder prints diagnostics every 2 seconds by default, including whether `/xrobot/controller_joy`, `/arm/cmd_pos`, hand commands, and camera images have arrived. Change `diag_interval` in the config to adjust or disable these messages.

To record into one fixed episode directory instead of repeatedly creating numbered episode directories, set `multi_episode: false` and pass that directory as the launcher's first argument.

If your camera topics differ, update `head_color_topic` and `head_depth_topic` in the config.

Each saved frame PKL has this structure:

```text
{
  "arm_joints": {"left": float32[7], "right": float32[7]},
  "hand_joints": {"left": float32[6], "right": float32[6]},
  "force_sensor": {"left": float32[N], "right": float32[N]},
  "control": {
    "arm": {"position": {"left": float32[7], "right": float32[7]}},
    "hand": {"position": {"left": float64[1], "right": float64[1]}}
  },
  "images": {"head": uint8 compressed bytes},
  "depths": {"head": uint8 compressed bytes}
}
```

Then convert with the existing pkl-to-hdf5 script:

```bash
python /path/to/convert_pkl_to_hdf5.py \
  --src_root ~/vla_data/walker_dual_arm/pkl/act_pick \
  --out_root ~/vla_data/walker_dual_arm/hdf5
```

## 5. Walker Whole-Body Real-Robot Teleoperation

This path runs the 30-DOF Walker policy against live motor status and IMU data. It starts in
dry-run mode; no motor command is published unless `--publish_commands` is explicitly supplied.

```bash
source .venv/bin/activate
source /path/to/walker_ros2/install/setup.bash
bash scripts/teleop_real.sh walker exported_policy/walker/walker_0822_small_dr.onnx --device cpu
```

After checking the diagnostics and motor directions, enable commands:

```bash
bash scripts/teleop_real.sh walker exported_policy/walker/walker_0822_small_dr.onnx \
  --publish_commands
```

The complete Walker real-robot topics, motor IDs, stale-state timeouts, limits, and safety
switches are in `deployment/configs/robot/walker/teleop_real.yaml`. Left X returns the target to
the default pose and exits. Keep `--allow_motor_errors` and `--disable_joint_limits` disabled
unless the corresponding hardware checks have been completed.

## 6. Motion Streaming And Offline Evaluation

Stream a retargeted motion PKL/YAML to the same Redis action key used by sim2sim:

```bash
bash scripts/start_motion_server.sh walker /path/to/walker_motion.pkl
```

Set `MOTION_VIS=0` for headless operation. Defaults are in
`deployment/configs/tools/motion_server.yaml`; the server publishes
`action_body_<robot>`, `motion_active_<robot>`, and `motion_done_<robot>`.

Evaluate a recorded sim trajectory against a motion file:

```bash
bash scripts/eval.sh sim_pkl/walker/run.pkl /path/to/walker_motion.pkl walker
```

The evaluator writes JSON/CSV metrics under `deployment/eval_outputs` by default. Its runtime
defaults are in `deployment/configs/tools/eval_sim_tracking.yaml` and leaderboard settings remain
in `deployment/data_utils/eval_sim_tracking_config.json`.

## 7. Tienkung Rich Data Recording

The Tienkung publisher can record repeated B/Y-controlled episodes containing retargeted motion,
controller data, ROS state, hand commands, and optional camera frames:

```bash
bash scripts/record_tienkung.sh ~/vla_data/tienkung/pick_red_block \
  "pick up the red block and place it into the box"
```

Recording is configured in `deployment/configs/robot/tienkung/teleop_real.yaml`. Use
`--record_camera` only when the camera topics are available and validated. See
`DATA_COLLECTION.md` for the PKL schema and topic checklist.

## 8. Quick Checks

Check Python files and the Tienkung XRobot IK config:

```bash
source .venv/bin/activate
python -m py_compile \
  deployment/scripts/xrobot_teleop_to_sim.py \
  deployment/scripts/xrobot_teleop_to_real.py \
  deployment/scripts/xrobot_teleop_to_walker_arms.py \
  deployment/scripts/server_low_level_g1_sim.py \
  deployment/scripts/server_low_level_tienkung_sim.py \
  data_processing/general_motion_retargeting/xrobot_utils.py

python -m json.tool data_processing/general_motion_retargeting/ik_configs/xrobot_to_tienkung.json >/tmp/xrobot_to_tienkung.checked.json
python -m json.tool data_processing/general_motion_retargeting/ik_configs/xrobot_to_walker.json >/tmp/xrobot_to_walker.checked.json
```

Check that GMR can load the teleop robots:

```bash
source .venv/bin/activate
PYTHONPATH=. python - <<'PY'
from data_processing.general_motion_retargeting import GeneralMotionRetargeting
from deployment.robot_specs import get_robot_spec
from deployment.data_utils.params import DEFAULT_MIMIC_OBS

for robot in ("unitree_g1", "tienkung", "walker"):
    gmr = GeneralMotionRetargeting(src_human="xrobot", tgt_robot=robot, actual_human_height=1.6, verbose=False)
    spec = get_robot_spec(robot)
    qpos = gmr.configuration.data.qpos.copy()
    print(robot, "qpos", qpos.shape, "joints", qpos[7:].shape[0], "mimic", DEFAULT_MIMIC_OBS[robot].shape)
    assert qpos[7:].shape[0] >= spec.num_actions
    assert DEFAULT_MIMIC_OBS[robot].shape == (spec.n_mimic_obs,)
PY
```

Check the real teleop launcher:

```bash
bash -n scripts/teleop_real.sh
bash -n scripts/teleop_walker_arms.sh
bash -n scripts/record_walker_vla.sh
```

Preview live XRobot retargeting in MuJoCo without commanding the real robot:

```bash
source .venv/bin/activate
PYTHONPATH="$PWD/data_processing:$PWD" \
  python deployment/scripts/preview_xrobot_retarget.py --robot walker
```

Use this before real Walker arm teleoperation when tuning `xrobot_to_walker.json`. If the MuJoCo Walker pose is already wrong here, fix the retargeting config first. If this preview looks correct but the real robot does not, tune the real-robot joint sign/offset mapping before publishing to `/arm/cmd_pos`.

## 6. Common Troubleshooting

If teleop prints that `xrobotoolkit_sdk` is unavailable, install the SDK binding into `.venv` and make sure the Pico/XRobot PC service is running.

If Tienkung retargeting fails, verify that `data_processing/general_motion_retargeting/ik_configs/xrobot_to_tienkung.json` exists and that `.venv` has `mink` and `mujoco` installed.

If Walker arm retargeting fails, verify that `data_processing/general_motion_retargeting/ik_configs/xrobot_to_walker.json` exists and that the terminal has both `.venv` and the ROS 2 workspace containing `bodyctrl_msgs` sourced.
