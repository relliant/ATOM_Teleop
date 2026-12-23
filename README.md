# ATOM_Teleop

Independent XR teleoperation and deployment runtime extracted from the ATOM whole-body-control
repository. It contains online teleoperation, motion streaming, real-robot dry-run/command
paths, policy I/O validation, and the supported ROS 2 data recorders. Policy training itself is
still maintained outside this checkout.

## Included Paths

| Path | Robots | Transport | Consumer |
|---|---|---|---|
| `scripts/teleop.sh` | Unitree G1, TienKung, Walker | Redis | MuJoCo sim2sim/policy runtime |
| `scripts/teleop_real.sh` | TienKung, Walker | ROS 2 | Motion reference or Walker whole-body policy |
| `scripts/teleop_walker_arms.sh` | Walker | ROS 2 motor and hand topics | Walker arm/hand controllers |
| `scripts/sim2sim.sh` | G1, TienKung, Walker | Redis + ONNX | Included MuJoCo servers |
| `deployment/scripts/preview_xrobot_retarget.py` | G1, TienKung, Walker | Local | MuJoCo preview |
| `deployment/scripts/diagnose_xrobot_sdk.py` | XR input | Local | SDK diagnostics |
| `scripts/record_walker_vla.sh` | Walker | ROS 2 | VLA episode recorder |
| `scripts/record_tienkung.sh` | TienKung | ROS 2 | Rich B/Y-controlled episode recorder |
| `scripts/start_motion_server.sh` | G1, TienKung, Walker | Redis | PKL/YAML motion streaming |
| `scripts/eval.sh` | G1, TienKung, Walker | Offline | Sim trajectory tracking evaluation |

The repository also includes the required GMR code, XRobot IK configurations, robot models,
and the minimal XRoboToolkit Python binding source/runtime files.

## Requirements

- Ubuntu 22.04 and Python 3.10
- XRoboToolkit PC service and a connected PICO application
- Redis for sim teleoperation
- A policy ONNX file for sim2sim
- Robot-specific ROS 2 workspaces for real-robot operation

Create the Python environment:

```bash
cd ~/lsy_ws/Humanoid/Teleoperation/ATOM_Teleop
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install ./XRoboToolkit-PC-Service-Pybind
python scripts/check_install.py
```

The ROS 2 message packages (`rclpy`, `sensor_msgs`, `bodyctrl_msgs`, `tienkung_interfaces`,
and `cv_bridge`) come from the relevant ROS 2 workspace and are intentionally not installed
from PyPI. Unitree G1 real control additionally requires `unitree_sdk2py`.

## Controller Mapping

- Right A: toggle `idle -> teleop -> pause -> teleop`
- Left X: safely return to the default reference and exit
- Left/right index triggers: close/open the corresponding Inspire hand
- Walker recorder: B starts an episode and Y saves/stops it

TienKung real teleoperation treats Left X as a dedicated exit path even when an additional
`exit_button_field` is configured.

## Configuration

Runtime defaults live in `deployment/configs/`:

| Directory | Configuration |
|---|---|
| `robot/g1/` | Simulation, Pico teleoperation, and real-robot policy server |
| `robot/tienkung/` | Simulation, Pico-to-simulation, and ROS 2 teleoperation |
| `robot/walker/` | Simulation, full-body and arm teleoperation, VLA recording, and control data |
| `shared/` | Robot specifications and shared teleoperation defaults |
| `tools/` | Retargeting preview and XR diagnostics |
| `tools/motion_server.yaml`, `tools/eval_sim_tracking.yaml` | Motion streaming and offline evaluation |

GMR model paths, IK mappings, base links, and viewer distances are in
`data_processing/general_motion_retargeting/configs/retargeting.yaml`.

Every deployment runtime entry point accepts `--config /path/to/config.yaml`. The command line is kept
for values that naturally change per run: robot selection, policy path, recording output and
instruction, recording result, and recording toggles. Edit or copy a YAML file for all other
settings.

## Sim Teleoperation

Start Redis:

```bash
sudo systemctl start redis-server
```

Start the policy consumer in terminal 1:

```bash
source .venv/bin/activate
bash scripts/sim2sim.sh tienkung /path/to/tienkung_policy.onnx
```

Start XR retargeting in terminal 2:

```bash
source .venv/bin/activate
bash scripts/teleop.sh tienkung
```

For Walker full-body Pico teleoperation in simulation, start the 30-DOF Walker policy server
and XR publisher in separate terminals:

```bash
bash scripts/sim2sim.sh walker /path/to/walker_policy.onnx
bash scripts/teleop.sh walker
```

The Walker policy must use the observation/action dimensions declared in
`deployment/configs/shared/robots.yaml`
(`1477` observations and `30` actions).

For Walker whole-body real-robot operation, use the dry-run default first:

```bash
bash scripts/teleop_real.sh walker /path/to/walker_policy.onnx --device cpu
```

Add `--publish_commands` only after motor status, IMU freshness, joint limits, and target
directions have been checked. The complete command and topic configuration is in
`deployment/configs/robot/walker/teleop_real.yaml`.

## TienKung Real Robot

Source the external ROS 2 policy-runner workspace, then start the publisher:

```bash
source .venv/bin/activate
source /path/to/WBFM_tk_ros2/install/setup.bash
bash scripts/teleop_real.sh tienkung
```

Published topics:

- `/tienkung/motion_reference`
- `/inspire_hand/ctrl/left_hand`
- `/inspire_hand/ctrl/right_hand`

The policy runner owns robot-state acquisition, policy inference, and motor commands. This
repository only publishes the retargeted motion reference and hand commands.

TienKung rich recording is available through the same process:

```bash
bash scripts/record_tienkung.sh ~/vla_data/tienkung/pick_red_block \
  "pick up the red block and place it into the box"
```

## Walker Arms And Data Recording

Source the Walker ROS 2 workspace and launch arm teleoperation:

```bash
source .venv/bin/activate
source /path/to/walker_ros2/install/setup.bash
bash scripts/teleop_walker_arms.sh
```

The arm publisher commands motors `11-17` and `21-27`. Start the VLA recorder separately:

```bash
bash scripts/record_walker_vla.sh \
  ~/vla_data/walker_task \
  "Pick up the object"
```

Pass `--success` or `--no-success` after the instruction when the episode result is known.

Camera, topic, and episode settings are in `deployment/configs/robot/walker/record_vla.yaml`. The
default compressed color topic is `/camera/color/image_raw/compressed`.

## Diagnostics

```bash
python deployment/scripts/diagnose_xrobot_sdk.py
python deployment/scripts/preview_xrobot_retarget.py --robot tienkung
```

The preview waits for live body data before opening MuJoCo. If the timestamp remains zero,
verify that the PICO app is connected to the same XRoboToolkit PC service as the Python SDK.

See `TELEOP_STARTUP.md` and `DATA_COLLECTION.md` for the detailed ROS 2, motion streaming,
evaluation, and camera startup sequences.

## External Boundaries

This repository intentionally does not include:

- policy training or motion datasets
- TienKung `WBFM_tk_ros2`
- Walker ROS 2 message/controller workspace (required for actual command publishing)
- Unitree SDK runtime
- robot policy ONNX files
