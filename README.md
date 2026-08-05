# ATOM_Teleop

Independent XR teleoperation runtime extracted from the ATOM whole-body-control repository.
It contains the online teleoperation path only; policy training, datasets, and PPO code are not
part of this repository.

## Included Paths

| Path | Robots | Transport | Consumer |
|---|---|---|---|
| `scripts/teleop.sh` | Unitree G1, TienKung | Redis | MuJoCo sim2sim/policy runtime |
| `scripts/teleop_real.sh` | TienKung | ROS 2 `MotionReference` | `WBFM_tk_ros2` policy runner |
| `scripts/teleop_walker_arms.sh` | Walker | ROS 2 motor and hand topics | Walker arm/hand controllers |
| `scripts/sim2sim.sh` | G1, TienKung, Walker | Redis + ONNX | Included MuJoCo servers |
| `deployment/scripts/preview_xrobot_retarget.py` | G1, TienKung, Walker | Local | MuJoCo preview |
| `deployment/scripts/diagnose_xrobot_sdk.py` | XR input | Local | SDK diagnostics |
| `deployment/scripts/record_walker_vla_pkl.py` | Walker | ROS 2 | VLA episode recorder |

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
python -m pip install pybind11 cmake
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
`--exit_button_field` is configured.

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

Use `g1` instead of `tienkung` for Unitree G1. Walker sim2sim is available through
`scripts/sim2sim.sh walker`, while Walker XR control currently targets the real dual arms.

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

## Walker Arms And Data Recording

Source the Walker ROS 2 workspace and launch arm teleoperation:

```bash
source .venv/bin/activate
source /path/to/walker_ros2/install/setup.bash
bash scripts/teleop_walker_arms.sh
```

The arm publisher commands motors `11-17` and `21-27`. Start the VLA recorder separately:

```bash
python deployment/scripts/record_walker_vla_pkl.py \
  --output ~/vla_data/walker_task \
  --instruction "Pick up the object"
```

Run `python deployment/scripts/record_walker_vla_pkl.py --help` for camera, topic, and episode
options. The default compressed color topic is `/camera/color/image_raw/compressed`.

## Diagnostics

```bash
python deployment/scripts/diagnose_xrobot_sdk.py
python deployment/scripts/preview_xrobot_retarget.py --robot tienkung
```

The preview waits for live body data before opening MuJoCo. If the timestamp remains zero,
verify that the PICO app is connected to the same XRoboToolkit PC service as the Python SDK.

See `TELEOP_STARTUP.md` for the detailed ROS 2 and camera startup sequence.

## External Boundaries

This repository intentionally does not include:

- policy training or motion datasets
- TienKung `WBFM_tk_ros2`
- Walker ROS 2 message/controller workspace
- Unitree SDK runtime
- robot policy ONNX files
