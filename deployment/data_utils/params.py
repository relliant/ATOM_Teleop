import numpy as np

DEFAULT_MIMIC_OBS_G1 = np.concatenate([
                    np.array([0, 0]), # xy velocity
                    np.array([0.8]), # z position
                    np.array([0, 0]), # roll/pitch
                    np.array([0]), # yaw angular velocity
                    # 29 dof
                    np.array([-0.2, 0.0, 0.0, 0.4, -0.2, 0.0,  # left leg (6)
                            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,  # right leg (6)
                            0.0, 0.0, 0.0, # torso (1)
                            0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0, # left arm (7)
                            0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0, # right arm (7)
                        ])
                ])

DEFAULT_MIMIC_OBS_G1_MIXED_MODE = np.concatenate([
                    np.array([0, 0]), # xy velocity
                    np.array([0.8]), # z position
                    np.array([0, 0]), # roll/pitch
                    np.array([0]), # yaw angular velocity
                    # 29 dof
                    np.array([-0.2, 0.0, 0.0, 0.4, -0.2, 0.0,  # left leg (6)
                            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,  # right leg (6)
                            0.0, 0.0, 0.0, # torso (1)
                            0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0, # left arm (7)
                            0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0, # right arm (7)
                        ]),
                    np.array([1.0, 0.0]) # mode indicator
                ])

DEFAULT_MIMIC_OBS_T1 = np.concatenate([
                    np.array([ 0.6]),
                    np.array([0, 0, 0]),
                    np.array([0, 0, 0]),
                    np.array([ 0.0]),
                    # 21 dof
                    np.array([
                        0.25, -1.4, 0.0, -0.5, # left arm
                        0.25, 1.4, 0.0, 0.5, # right arm
                        0.0, # waist
                        -0.1, 0.0, 0.0, 0.2, -0.1, 0.0, # left leg
                        -0.1, 0.0, 0.0, 0.2, -0.1, 0.0, # right leg
                    ])
                ])

DEFAULT_MIMIC_OBS_TODDY = np.concatenate([
                    np.array([ 0.3]),
                    np.array([0, 0, 0]),
                    np.array([0, 0, 0]),
                    np.array([ 0.0]),
                    # 21 dof
                    np.array([
                        0.0, 0.0, # waist (2)
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left leg (6)
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right leg (6)
                        0, -0.3, 0, 0.0, # left arm (4)
                        0, -0.3, 0, 0.0, # right arm (4)
                      
                    ])
                ])

DEFAULT_MIMIC_OBS_TIENKUNG = np.concatenate([
                    np.array([0, 0]),  # xy velocity
                    np.array([1.0]),   # z position — from MJCF pelvis pos="0 0 1.0"
                    np.array([0, 0]),  # roll/pitch
                    np.array([0]),     # yaw angular velocity
                    # 20 dof: left leg (6), right leg (6), left arm (4), right arm (4)
                    # Official TienKung-Lab reference config joint angles
                    np.array([
                        0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # left leg
                        0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # right leg
                        0.0,  0.1, 0.0, -0.3,              # left arm
                        0.0, -0.1, 0.0, -0.3,              # right arm
                    ])
                ])

DEFAULT_MIMIC_OBS_WALKER = np.concatenate([
                    np.array([0, 0]),  # xy velocity
                    np.array([1.0]),   # z position — Base_link pos="0 0 1.0"
                    np.array([0, 0]),  # roll/pitch
                    np.array([0]),     # yaw angular velocity
                    # 30 dof motion obs: legs(12) + waist(1) + head(3) + arms(14)
                    np.array([
                        0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # left leg
                        0.0, -0.5, 0.0, 1.0, -0.5, 0.0,   # right leg
                        0.0,                                # waist_yaw
                        0.0, 0.0, 0.0,                      # extra dof columns (e.g. head)
                        0.0,  0.1, 0.0, -0.3, 0.0, 0.0, 0.0,  # left arm
                        0.0, -0.1, 0.0, -0.3, 0.0, 0.0, 0.0,  # right arm
                    ])
                ])

DEFAULT_MIMIC_OBS = {
    "unitree_g1": DEFAULT_MIMIC_OBS_G1,
    "unitree_g1_mixed_mode": DEFAULT_MIMIC_OBS_G1_MIXED_MODE,
    "booster_t1": DEFAULT_MIMIC_OBS_T1,
    "stanford_toddy": DEFAULT_MIMIC_OBS_TODDY,
    "tienkung": DEFAULT_MIMIC_OBS_TIENKUNG,
    "walker": DEFAULT_MIMIC_OBS_WALKER,
}


DEFAULT_HAND_POSE_G1 = {
    "left": {
        "open": np.zeros(7, dtype=np.float32),
        # thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1
        "close": np.array([
            0.0,
            1.0,
            1.74,
            -1.57,
            -1.74,
            -1.57,
            -1.74,
        ], dtype=np.float32),
        "open_pinch": np.array([
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.57,
            -1.74,
        ], dtype=np.float32),
        "close_pinch": np.array([
            0.8,
            0.7037,
            0.2937,
            -1.57,
            -1.74,
            -1.57,
            -1.74,
        ], dtype=np.float32),
    },
    "right": {
        "open": np.zeros(7, dtype=np.float32),
        # thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1
        "close": np.array([
            0.0,
            -1.0,
            -1.74,
            1.57,
            1.74,
            1.57,
            1.74,
        ], dtype=np.float32),
        "open_pinch": np.array([
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.57,
            1.74,
        ], dtype=np.float32),
        "close_pinch": np.array([
            0.8,
            -0.7037,
            -0.2937,
            1.57,
            1.74,
            1.57,
            1.74,
        ], dtype=np.float32),
    },
}

DEFAULT_HAND_POSE = {
    "unitree_g1": DEFAULT_HAND_POSE_G1,
    "unitree_g1_with_hands": DEFAULT_HAND_POSE_G1,
    "tienkung": {
        "left": {
            "open": np.zeros(7, dtype=np.float32),
            "close": np.zeros(7, dtype=np.float32),
        },
        "right": {
            "open": np.zeros(7, dtype=np.float32),
            "close": np.zeros(7, dtype=np.float32),
        },
    },
    "walker": {
        "left": {
            "open": np.zeros(7, dtype=np.float32),
            "close": np.zeros(7, dtype=np.float32),
        },
        "right": {
            "open": np.zeros(7, dtype=np.float32),
            "close": np.zeros(7, dtype=np.float32),
        },
    },
}
