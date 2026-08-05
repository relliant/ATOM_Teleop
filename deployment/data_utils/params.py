"""Compatibility exports for configurable teleoperation default poses."""

import numpy as np

from deployment.configuration import default_config_path, load_yaml_config


_CONFIG = load_yaml_config(default_config_path("shared/teleop_defaults.yaml"))

DEFAULT_MIMIC_OBS = {
    robot: np.asarray(values)
    for robot, values in _CONFIG["mimic_observations"].items()
}

DEFAULT_HAND_POSE = {
    robot: {
        side: {
            pose: np.asarray(values, dtype=np.float32)
            for pose, values in poses.items()
        }
        for side, poses in sides.items()
    }
    for robot, sides in _CONFIG["hand_poses"].items()
}

# Preserve the existing public constants for downstream users.
DEFAULT_MIMIC_OBS_G1 = DEFAULT_MIMIC_OBS["unitree_g1"]
DEFAULT_MIMIC_OBS_G1_MIXED_MODE = DEFAULT_MIMIC_OBS["unitree_g1_mixed_mode"]
DEFAULT_MIMIC_OBS_T1 = DEFAULT_MIMIC_OBS["booster_t1"]
DEFAULT_MIMIC_OBS_TODDY = DEFAULT_MIMIC_OBS["stanford_toddy"]
DEFAULT_MIMIC_OBS_TIENKUNG = DEFAULT_MIMIC_OBS["tienkung"]
DEFAULT_MIMIC_OBS_WALKER = DEFAULT_MIMIC_OBS["walker"]
DEFAULT_HAND_POSE_G1 = DEFAULT_HAND_POSE["unitree_g1"]
