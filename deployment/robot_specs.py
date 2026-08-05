from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from deployment.configuration import default_config_path, load_yaml_config


@dataclass(frozen=True)
class RobotSpec:
    name: str
    num_actions: int
    n_mimic_obs: int
    n_proprio: int
    n_obs_single: int
    history_len: int
    total_obs_size: int
    default_dof_pos: np.ndarray
    action_scale: np.ndarray
    ankle_indices: List[int]
    policy_frequency_hz: int
    joint_order_policy: List[str]
    ros_topics: Dict[str, str]
    mujoco_default_qpos: Optional[np.ndarray] = None
    stiffness: Optional[np.ndarray] = None
    damping: Optional[np.ndarray] = None
    torque_limits: Optional[np.ndarray] = None

    def to_manifest_dict(self) -> Dict[str, object]:
        return {
            "robot": self.name,
            "num_actions": int(self.num_actions),
            "n_mimic_obs": int(self.n_mimic_obs),
            "n_proprio": int(self.n_proprio),
            "n_obs_single": int(self.n_obs_single),
            "history_len": int(self.history_len),
            "total_obs_size": int(self.total_obs_size),
            "policy_frequency_hz": int(self.policy_frequency_hz),
            "default_dof_pos": self.default_dof_pos.astype(float).tolist(),
            "action_scale": self.action_scale.astype(float).tolist(),
            "ankle_indices": list(self.ankle_indices),
            "joint_order_policy": list(self.joint_order_policy),
            "ros_topics": dict(self.ros_topics),
        }


def _float_array(value, expected_size: int, field: str, robot: str) -> np.ndarray:
    if np.isscalar(value):
        result = np.full(expected_size, value, dtype=np.float32)
    else:
        result = np.asarray(value, dtype=np.float32)
    if result.shape != (expected_size,):
        raise ValueError(
            f"shared/robots.yaml: {robot}.{field} must contain {expected_size} values, "
            f"got shape {result.shape}"
        )
    return result


def _load_robot_specs() -> Dict[str, RobotSpec]:
    raw_specs = load_yaml_config(default_config_path("shared/robots.yaml"))
    specs: Dict[str, RobotSpec] = {}
    for name, values in raw_specs.items():
        if not isinstance(values, dict):
            raise ValueError(f"shared/robots.yaml: {name} must be a mapping")
        num_actions = int(values["num_actions"])
        joint_order = list(values["joint_order_policy"])
        if len(joint_order) != num_actions:
            raise ValueError(
                f"shared/robots.yaml: {name}.joint_order_policy must contain "
                f"{num_actions} values"
            )
        specs[name] = RobotSpec(
            name=name,
            num_actions=num_actions,
            n_mimic_obs=int(values["n_mimic_obs"]),
            n_proprio=int(values["n_proprio"]),
            n_obs_single=int(values["n_obs_single"]),
            history_len=int(values["history_len"]),
            total_obs_size=int(values["total_obs_size"]),
            default_dof_pos=_float_array(
                values["default_dof_pos"], num_actions, "default_dof_pos", name
            ),
            action_scale=_float_array(
                values["action_scale"], num_actions, "action_scale", name
            ),
            ankle_indices=[int(index) for index in values["ankle_indices"]],
            policy_frequency_hz=int(values["policy_frequency_hz"]),
            joint_order_policy=joint_order,
            ros_topics=dict(values["ros_topics"]),
            mujoco_default_qpos=_float_array(
                values["mujoco_default_qpos"],
                num_actions + 7,
                "mujoco_default_qpos",
                name,
            ),
            stiffness=_float_array(values["stiffness"], num_actions, "stiffness", name),
            damping=_float_array(values["damping"], num_actions, "damping", name),
            torque_limits=_float_array(
                values["torque_limits"], num_actions, "torque_limits", name
            ),
        )
    return specs


ROBOT_SPECS = _load_robot_specs()


def get_robot_spec(name: str) -> RobotSpec:
    try:
        return ROBOT_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown robot spec: {name}") from exc
