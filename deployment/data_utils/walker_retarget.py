"""PICO retargeting for the SuperMimic Walker simulation publisher only."""

import math

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


_FEET = ("Left_Foot", "Right_Foot")
_ANKLES = ("Left_Ankle", "Right_Ankle")
_LEG_JOINTS = ("hip_roll", "hip_pitch", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")


class WalkerReference:
    """PICO ankle targets and Walker safeguards shared by simulation IK backends."""

    def __init__(self, model, human_height):
        self.model = model
        self.human_height = human_height
        self.foot_to_ankle = {}
        # Keep FK separate from the solver's unmodified seed for the next frame.
        self.fk = mj.MjData(model)
        self.legs = np.array(
            [[model.joint(f"{joint}_{side}_joint").id for joint in _LEG_JOINTS] for side in ("l", "r")]
        )
        self.indices = model.jnt_qposadr[self.legs]
        self.limits = model.jnt_range[self.legs]
        self.cylinders = []
        for side in ("l", "r"):
            foot = model.body(f"ankle_roll_{side}_link").id
            geoms = np.flatnonzero(
                (model.geom_bodyid == foot) & (model.geom_type == mj.mjtGeom.mjGEOM_CYLINDER)
            )
            if len(geoms) != 2:
                raise ValueError(f"Expected two Walker sole cylinders for foot {side}")
            self.cylinders.extend(geoms)
        self.radius, self.half_length = model.geom_size[self.cylinders, :2].T

    def sole_height(self, qpos):
        """Lowest support point of the tilted cylinders, including the round sides."""
        self.fk.qpos[:] = qpos
        mj.mj_fwdPosition(self.model, self.fk)
        z = self.fk.geom_xpos[self.cylinders, 2]
        axis_z = self.fk.geom_xmat[self.cylinders, 8]
        radial = np.sqrt(np.maximum(0.0, 1.0 - axis_z**2))
        return float(np.min(z - self.half_length * np.abs(axis_z) - self.radius * radial))

    def _ankle_targets(self, human):
        # The SDK Foot sits about 11 cm ahead of Ankle. Keep its orientation
        # and its name (GMR uses the name for floor alignment), replace only XYZ.
        targets = {}
        for foot, ankle in zip(_FEET, _ANKLES, strict=True):
            point, quat = human[foot]
            rotation = Rotation.from_quat(quat, scalar_first=True)
            sample = human.get(ankle)
            position = np.asarray(sample[0], dtype=float) if sample is not None else None
            if (
                position is not None
                and position.shape == (3,)
                and position.any()
                and 0.02 < np.linalg.norm(position - point) < 0.30
            ):
                self.foot_to_ankle[foot] = rotation.inv().apply(position - point)
            elif foot in self.foot_to_ankle:
                # Bridge missing samples with the last measured local offset. A
                # switch to the forefoot mid-stride would create a velocity spike.
                position = point + rotation.apply(self.foot_to_ankle[foot])
            else:
                return None
            targets[foot] = (position, quat)
        return targets

    def _finish(self, qpos, human, feet):
        pelvis = human["Pelvis"][0]
        # Preserve measured travel in metres independently of body scaling and
        # wrist fitting. The existing publisher still aligns each live segment.
        qpos[:2] = pelvis[:2]
        if feet is not None:
            left, right = (feet[key][0][2] for key in _FEET)
            span = (pelvis[2] - min(left, right)) * 1.65 / self.human_height
            self._fit_legs(qpos, span, abs(left - right))
        # Recompute the reference height after fitting the legs. In a deep
        # crouch the new sole can be over 10 cm below the original IK floor.
        qpos[2] -= self.sole_height(qpos)
        return qpos

    def _fit_legs(self, qpos, span, ankle_gap):
        """Use relative ankle height as a double-support cue, retaining swing motion."""
        legs = qpos[self.indices]
        # At 1.65 m stature, normal walking spans about 0.8 m. Deep flexion
        # can turn one tracked foot past vertical and drive a hip to its stop.
        t = np.clip((0.68 - span) / 0.28, 0.0, 1.0)
        if t > 0:
            weight = 0.85 * t * t * (3.0 - 2.0 * t)
            # Equal 40 cm links, allowing for the difference in pelvis-to-hip
            # offsets. Keep knee and ankle travel in reserve for the rise.
            bend = min(2.10, 2.0 * math.acos(np.clip((span - 0.04) / 0.8, 0.0, 1.0)))
            half = -0.5 * bend
            balanced = np.array(
                [
                    [0.10, half, 0.0, bend, half, -0.10],
                    [-0.10, half, 0.0, bend, half, 0.10],
                ]
            )
            legs += weight * (balanced - legs)
            angles = Rotation.from_quat(qpos[3:7], scalar_first=True).as_euler("xyz")
            angles[:2] *= 1.0 - weight
            qpos[3:7] = Rotation.from_euler("xyz", angles).as_quat(scalar_first=True)

        # Walker's hips are wider than the SDK skeleton. Widen the stance by
        # about 3 cm per side, fading out as either ankle lifts by 1.5–4.5 cm.
        level = np.clip((0.045 - ankle_gap) / 0.03, 0.0, 1.0)
        spread = 0.04 * level * np.clip((span - 0.66) / 0.09, 0.0, 1.0)
        legs[:, 0] += (spread, -spread)
        legs[:, 5] -= (spread, -spread)
        qpos[self.indices] = np.clip(legs, self.limits[..., 0], self.limits[..., 1])


class WalkerRetarget(WalkerReference):
    """Adapt the targets and the returned reference of one private, stateful GMR solver."""

    def __init__(self, ik, human_height):
        super().__init__(ik.model, human_height)
        self.ik = ik
        # GMR applies table 1's local position offsets to both stages. Ankle
        # centres need no extra rotated 5 cm offset. Keep the original for fallback.
        self.ankle_offsets = {**ik.pos_offsets1, **{key: np.zeros(3) for key in _FEET}}

    def retarget(self, human):
        feet = self._ankle_targets(human)
        targets = human.copy()
        for ankle in _ANKLES:
            targets.pop(ankle, None)
        offsets = self.ik.pos_offsets1
        if feet is not None:
            targets.update(feet)
            self.ik.pos_offsets1 = self.ankle_offsets
        try:
            qpos = self.ik.retarget(targets, offset_to_ground=True)
        finally:
            self.ik.pos_offsets1 = offsets
        return self._finish(qpos, human, feet)
