#!/usr/bin/env python3
import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

CORE_MODULES = [
    "mink",
    "mujoco",
    "numpy",
    "redis",
    "rich",
    "scipy",
    "torch",
    "xrobotoolkit_sdk",
]

OPTIONAL_ROS_MODULES = [
    "rclpy",
    "sensor_msgs",
    "bodyctrl_msgs",
    "tienkung_interfaces",
    "cv_bridge",
]

REQUIRED_FILES = [
    "data_processing/general_motion_retargeting/ik_configs/xrobot_to_g1.json",
    "data_processing/general_motion_retargeting/ik_configs/xrobot_to_tienkung.json",
    "data_processing/general_motion_retargeting/ik_configs/xrobot_to_walker.json",
    "data_processing/assets/unitree_g1/g1_mocap_29dof.xml",
    "data_processing/assets/tienkung/mjcf/tienkung.xml",
    "data_processing/assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml",
]


def module_available(name):
    return importlib.util.find_spec(name) is not None


def main():
    failures = []
    print("ATOM_Teleop installation check")

    for module in CORE_MODULES:
        available = module_available(module)
        print(f"  core module {module}: {'OK' if available else 'MISSING'}")
        if not available:
            failures.append(f"Python module: {module}")

    for module in OPTIONAL_ROS_MODULES:
        available = module_available(module)
        print(f"  ROS module  {module}: {'OK' if available else 'not sourced'}")

    for relative_path in REQUIRED_FILES:
        available = (REPO_ROOT / relative_path).is_file()
        print(f"  asset       {relative_path}: {'OK' if available else 'MISSING'}")
        if not available:
            failures.append(f"File: {relative_path}")

    if failures:
        print("\nInstallation is incomplete:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("\nCore teleoperation dependencies are ready.")


if __name__ == "__main__":
    main()

