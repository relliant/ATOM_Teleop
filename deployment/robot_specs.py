from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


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


_G1_JOINT_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


_TIENKUNG_JOINT_ORDER = [
    "hip_roll_l_joint",
    "hip_pitch_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_roll_r_joint",
    "hip_pitch_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
]


_WALKER_JOINT_ORDER = [
    "hip_roll_l_joint",
    "hip_pitch_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_roll_r_joint",
    "hip_pitch_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "waist_yaw_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "head_roll_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
]


ROBOT_SPECS: Dict[str, RobotSpec] = {
    "unitree_g1": RobotSpec(
        name="unitree_g1",
        num_actions=29,
        n_mimic_obs=35,
        n_proprio=92,
        n_obs_single=127,
        history_len=10,
        total_obs_size=1432,
        default_dof_pos=np.array([
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
            0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
        ], dtype=np.float32),
        action_scale=np.full(29, 0.5, dtype=np.float32),
        ankle_indices=[4, 5, 10, 11],
        policy_frequency_hz=50,
        joint_order_policy=_G1_JOINT_ORDER,
        ros_topics={
            "state_body": "state_body_unitree_g1",
            "state_hand_left": "state_hand_left_unitree_g1",
            "state_hand_right": "state_hand_right_unitree_g1",
            "action_body": "action_body_unitree_g1",
            "action_hand_left": "action_hand_left_unitree_g1",
            "action_hand_right": "action_hand_right_unitree_g1",
            "action_low_level": "action_low_level_unitree_g1",
        },
        mujoco_default_qpos=np.concatenate([
            np.array([0.0, 0.0, 0.793, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([
                -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
                -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.2, 0.0, 1.2, 0.0, 0.0, 0.0,
                0.0, -0.2, 0.0, 1.2, 0.0, 0.0, 0.0,
            ], dtype=np.float32),
        ]),
        stiffness=np.array([
            100, 100, 100, 150, 40, 40,
            100, 100, 100, 150, 40, 40,
            150, 150, 150,
            40, 40, 40, 40, 4.0, 4.0, 4.0,
            40, 40, 40, 40, 4.0, 4.0, 4.0,
        ], dtype=np.float32),
        damping=np.array([
            2, 2, 2, 4, 2, 2,
            2, 2, 2, 4, 2, 2,
            4, 4, 4,
            5, 5, 5, 5, 0.2, 0.2, 0.2,
            5, 5, 5, 5, 0.2, 0.2, 0.2,
        ], dtype=np.float32),
        torque_limits=np.array([
            100, 100, 100, 150, 40, 40,
            100, 100, 100, 150, 40, 40,
            150, 150, 150,
            40, 40, 40, 40, 4.0, 4.0, 4.0,
            40, 40, 40, 40, 4.0, 4.0, 4.0,
        ], dtype=np.float32),
    ),
    "tienkung": RobotSpec(
        name="tienkung",
        num_actions=20,
        n_mimic_obs=26,
        n_proprio=65,
        n_obs_single=91,
        history_len=10,
        total_obs_size=1027,
        default_dof_pos=np.array([
            0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
            0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
            0.0, 0.1, 0.0, -0.3,
            0.0, -0.1, 0.0, -0.3,
        ], dtype=np.float32),
        action_scale=np.full(20, 0.5, dtype=np.float32),
        ankle_indices=[4, 5, 10, 11],
        policy_frequency_hz=50,
        joint_order_policy=_TIENKUNG_JOINT_ORDER,
        ros_topics={
            "state_body": "state_body_tienkung",
            "state_hand_left": "state_hand_left_tienkung",
            "state_hand_right": "state_hand_right_tienkung",
            "state_neck": "state_neck_tienkung",
            "action_body": "action_body_tienkung",
            "action_hand_left": "action_hand_left_tienkung",
            "action_hand_right": "action_hand_right_tienkung",
            "action_neck": "action_neck_tienkung",
        },
        mujoco_default_qpos=np.concatenate([
            np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([
                0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
                0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
                0.0, 0.1, 0.0, -0.3,
                0.0, -0.1, 0.0, -0.3,
            ], dtype=np.float32),
        ]),
        stiffness=np.array([
            700, 700, 500, 700, 30, 16.8,
            700, 700, 500, 700, 30, 16.8,
            60, 20, 10, 10,
            60, 20, 10, 10,
        ], dtype=np.float32),
        damping=np.array([
            10, 10, 5, 10, 2.5, 1.4,
            10, 10, 5, 10, 2.5, 1.4,
            3, 1.5, 1, 1,
            3, 1.5, 1, 1,
        ], dtype=np.float32),
        torque_limits=np.array([
            180, 300, 180, 300, 60, 30,
            180, 300, 180, 300, 60, 30,
            52.5, 52.5, 52.5, 52.5,
            52.5, 52.5, 52.5, 52.5,
        ], dtype=np.float32),
    ),
    "walker": RobotSpec(
        name="walker",
        num_actions=30,
        n_mimic_obs=36,   # 6 + 30
        n_proprio=95,     # 3 + 2 + 3*30
        n_obs_single=131, # 36 + 95
        history_len=10,
        total_obs_size=1477,  # 131*11 + 36 (future obs)
        default_dof_pos=np.array([
            0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # left leg
            0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # right leg
            0.0,                                # waist_yaw
            0.0, 0.0, 0.0,                      # head
            0.0,  0.1, 0.0, -0.3, 0.0, 0.0, 0.0,  # left arm
            0.0, -0.1, 0.0, -0.3, 0.0, 0.0, 0.0,  # right arm
        ], dtype=np.float32),
        action_scale=np.full(30, 0.5, dtype=np.float32),
        ankle_indices=[4, 5, 10, 11],
        policy_frequency_hz=50,
        joint_order_policy=_WALKER_JOINT_ORDER,
        ros_topics={
            "state_body": "state_body_walker",
            "state_hand_left": "state_hand_left_walker",
            "state_hand_right": "state_hand_right_walker",
            "state_neck": "state_neck_walker",
            "action_body": "action_body_walker",
            "action_hand_left": "action_hand_left_walker",
            "action_hand_right": "action_hand_right_walker",
            "action_neck": "action_neck_walker",
        },
        mujoco_default_qpos=np.concatenate([
            np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([
                0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
                0.0, -0.5, 0.0, 1.0, -0.5, 0.0,
                0.0,
                0.0, 0.0, 0.0,
                0.0,  0.1, 0.0, -0.3, 0.0, 0.0, 0.0,
                0.0, -0.1, 0.0, -0.3, 0.0, 0.0, 0.0,
            ], dtype=np.float32),
        ]),
        stiffness=np.array([
            700, 700, 500, 700, 30, 16.8,
            700, 700, 500, 700, 30, 16.8,
            700,
            20, 20, 20,
            60, 20, 10, 10, 10, 10, 10,
            60, 20, 10, 10, 10, 10, 10,
        ], dtype=np.float32),
        damping=np.array([
            10, 10, 5, 10, 2.5, 1.4,
            10, 10, 5, 10, 2.5, 1.4,
            10,
            2, 2, 2,
            3, 1.5, 1, 1, 3, 3, 3,
            3, 1.5, 1, 1, 3, 3, 3,
        ], dtype=np.float32),
        torque_limits=np.array([
            180, 300, 180, 300, 60, 30,
            180, 300, 180, 300, 60, 30,
            120,
            6.3, 6.3, 6.3,
            52.5, 52.5, 52.5, 52.5, 15, 9, 9,
            52.5, 52.5, 52.5, 52.5, 15, 9, 9,
        ], dtype=np.float32),
    ),
}


def get_robot_spec(name: str) -> RobotSpec:
    try:
        return ROBOT_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown robot spec: {name}") from exc
