"""Optional RoboKit online IK for the SuperMimic Walker simulation publisher."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from deployment.data_utils.walker_retarget import WalkerReference


_EI = Path(__file__).resolve().parents[2] / "assets/walker/urdf/walker_tienkung_ei_nofinger.urdf"
# Local rotations from the already converted XRobot frames to EI link frames (wxyz).
_BODY = np.array([0.5, -0.5, 0.5, 0.5])
_LEFT_ARM = np.array([1, 0, 1, 0]) / np.sqrt(2)
_RIGHT_ARM = np.array([0, 1, 0, -1]) / np.sqrt(2)
_HEAD = (Rotation.from_quat(_BODY, scalar_first=True) * Rotation.from_euler("y", 15, degrees=True)).as_quat(
    scalar_first=True
)


def _online_solver(fps, device, hold_feet):
    try:
        from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOnlineConfig, LinkMapping
        from robokit.helpers.humanoid_retargeting.online import HumanoidRetargeterOnline
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from robokit.opt.population_solver import Stage
    except ImportError as exc:
        raise RuntimeError(
            "Walker RoboKit requires RoboKit 1.1.0. Run bash scripts/setup_walker_robokit.sh "
            "and activate .venv-robokit before starting the publisher."
        ) from exc

    # EI link -> (PICO point, local rotation, position and orientation weights).
    # The waist turns at the pelvis. Spine3 supplies its direction only.
    targets = {
        "pelvis": ("Pelvis", _BODY, 500, 160),
        "waist_yaw_link": ("Spine3", _BODY, 0, 50),
        "head_roll_link": ("Head", _HEAD, 0, 45),
    }
    for side, s, arm in (("Left", "l", _LEFT_ARM), ("Right", "r", _RIGHT_ARM)):
        targets.update(
            {
                f"hip_yaw_{s}_link": (f"{side}_Hip", _BODY, 0, 16),
                f"knee_pitch_{s}_link": (f"{side}_Knee", _BODY, 45, 12),
                f"ankle_roll_{s}_link": (f"{side}_Foot", _BODY, 450, 90),
                f"shoulder_yaw_{s}_link": (f"{side}_Shoulder", arm, 0, 24),
                f"elbow_pitch_{s}_link": (f"{side}_Elbow", arm, 60, 12),
                f"wrist_roll_{s}_link": (f"{side}_Wrist", arm, 230, 24),
            }
        )
    config = HumanoidRetargeterOnlineConfig(
        urdf_path=str(_EI),
        human_root_name="Pelvis",
        link_mapping={k: LinkMapping(v[0], rotation_offset=v[1]) for k, v in targets.items()},
        links={"left_ankle": "ankle_roll_l_link", "right_ankle": "ankle_roll_r_link"},
        # Keep the shoulder on its primary branch through arm raises. Sustained extreme
        # wrist pitch also destabilizes the deployed policy on an otherwise fixed pose.
        # These bounds apply inside IK only, leaving the robot's physical limits intact.
        joint_limits={
            "shoulder_roll_l_joint": (-0.26, 1.5),
            "shoulder_roll_r_joint": (-1.5, 0.26),
            "shoulder_yaw_l_joint": (-1.9, 1.9),
            "shoulder_yaw_r_joint": (-1.9, 1.9),
            "wrist_pitch_l_joint": (-0.55, 0.55),
            "wrist_pitch_r_joint": (-0.55, 0.55),
        },
        # Avoid the lengthy monolithic CUDA compile for EI. GPU solves use a CUDA graph.
        fused=device == "cpu",
        velocity_limit_dt=1.0 / fps,
        velocity_clamp_scale=0.8,
        hold_height=0.082 if hold_feet else 0.0,
        hold_speed=0.15,
    )
    config.term("target").position_weight = {k: v[2] for k, v in targets.items()}
    config.term("target").orientation_weight = {k: v[3] for k, v in targets.items()}
    # The actual support surfaces are the MJCF cylinders, independent of the visual hulls.
    config.term("floor").weight = 0.0
    config.term("smoothness").weight = 6.0
    # Damping matches the squared frame weights. With a small initial lambda all five
    # trials can be rejected near joint limits and leave the previous crouch frozen.
    config.solver.stages = [Stage(5, 1, LMOptimizerConfig(lm_lambda=1e4))]
    return HumanoidRetargeterOnline(config, device=device)


class WalkerRoboKit(WalkerReference):
    def __init__(self, human_height, joint_names, fps=50, *, device="cpu", hold_feet=False):
        if not np.isfinite([human_height, fps]).all() or human_height <= 0 or fps <= 0:
            raise ValueError("Walker RoboKit needs a positive finite operator height and frame rate")
        model = mj.MjModel.from_xml_path(str(_EI.with_name(_EI.stem + "_aligned.xml")))
        super().__init__(model, human_height)
        self.solver = _online_solver(fps, device, hold_feet)
        spec = self.solver.robot.spec
        order = tuple(model.joint(i).name for i in range(1, model.njnt))
        if (
            model.nq != 37
            or spec.base_link_name != "pelvis"
            or order != tuple(joint_names)
            or order != tuple(spec.actuated_joint_names)
        ):
            raise ValueError(
                "Walker EI URDF, MJCF and policy must have the same floating base and 30 ordered joints"
            )
        speeds = np.asarray(spec.actuated_joint_velocity_limits)
        if speeds.shape != (30,) or not np.all(np.isfinite(speeds) & (speeds > 0)):
            raise ValueError("Invalid Walker EI joint velocity limits")
        self.names = self.solver.human_joint_names
        self.ankles = [self.names.index(side + "_Foot") for side in ("Left", "Right")]
        self.root = self.names.index("Pelvis")
        self.solver.warmup(batch_size=1)
        # The first solve also compiles Warp kernels and captures the CUDA graph.
        probe = np.zeros((1, len(self.names), 7), dtype=np.float32)
        probe[:, :, 3] = 1
        self._solve(probe)
        self.solver.reset()

    def _solve(self, frame):
        out = self.solver.solve_numpy(frame)
        if out.shape != (1, 37) or not np.isfinite(out).all():
            raise ValueError("Invalid Walker RoboKit output, expected 37 finite qpos values")
        qpos = out[0].astype(np.float64)
        norm = np.linalg.norm(qpos[3:7])
        if abs(norm - 1.0) > 1e-3:
            raise ValueError("Invalid Walker RoboKit root quaternion")
        qpos[3:7] /= norm
        qpos[7:] = np.clip(qpos[7:], *self.model.jnt_range[1:].T)
        return qpos

    def retarget(self, human):
        feet = self._ankle_targets(human)
        if feet is None:
            # No measured ankle history yet. Reconstruct both from EI-forward foot frames.
            feet = {}
            for side, lateral in (("Left", 0.035), ("Right", -0.035)):
                name = side + "_Foot"
                point, quat = human[name]
                rotation = Rotation.from_quat([quat, _BODY], scalar_first=True)
                delta = (rotation[0] * rotation[1]).apply([0.105, lateral, -0.05])
                feet[name] = (point - delta, quat)
        poses = [feet.get(name, human[name]) for name in self.names]
        frame = np.array([[*xyz, *quat] for xyz, quat in poses], dtype=np.float64)
        norms = np.linalg.norm(frame[:, 3:], axis=1)
        if not np.isfinite(frame).all() or (norms < 1e-6).any():
            raise ValueError("Invalid PICO input for Walker RoboKit")
        frame[:, 3:] /= norms[:, None]
        # Scale limb lengths about the pelvis. Keep XY in measured metres even inside
        # the hold kernel. The lower ankle defines the floor in the headset's Z frame.
        root = frame[self.root, :3].copy()
        frame[:, :3] = (frame[:, :3] - root) * (1.65 / self.human_height)
        frame[:, :2] += root[:2]
        frame[:, 2] += 0.057 - frame[self.ankles, 2].min()
        # Allow for EI's lower hip axis. The measured ankle targets stay unchanged.
        frame[self.root, 2] += 0.06
        return self._finish(self._solve(frame[None]), human, feet)
