import argparse
import json
import os
import time
from collections import deque

import mujoco
import mujoco.viewer as mjv
import numpy as np
import redis
import torch
from rich import print
from tqdm import tqdm

from deployment.data_utils.params import DEFAULT_MIMIC_OBS
from deployment.data_utils.rot_utils import quatToEuler
from deployment.policy_runtime import build_proprio_output_path, load_onnx_policy
from deployment.robot_specs import get_robot_spec


def build_recording_name_from_motion(redis_client, robot_name: str, fallback: str) -> str:
    """Build recording file name from motion file path published by motion server."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fallback_stem, _ = os.path.splitext(fallback)

    if redis_client is None:
        return f"{fallback_stem}_{timestamp}.pkl"
    try:
        motion_path = redis_client.get(f"motion_file_path_{robot_name}")
        if motion_path is None:
            return f"{fallback_stem}_{timestamp}.pkl"
        motion_path = motion_path.decode("utf-8") if isinstance(motion_path, (bytes, bytearray)) else str(motion_path)
        motion_base = os.path.basename(motion_path)
        motion_stem, _ = os.path.splitext(motion_base)
        if motion_stem:
            return f"{motion_stem}_{timestamp}.pkl"
    except Exception:
        return f"{fallback_stem}_{timestamp}.pkl"
    return f"{fallback_stem}_{timestamp}.pkl"


class WalkerSimController:
    """Sim2sim controller for Walker humanoid robot (30 control DOFs)."""

    def __init__(self,
                 xml_file,
                 policy_path,
                 device='cuda',
                 record_video=False,
                 record_proprio=False,
                 measure_fps=False,
                 limit_fps=True,
                 policy_frequency=50,
                 redis_ip='localhost',
                 redis_db=0,
                 log_dir=None,
                 robot_name='walker',
                 diag_interval=100,
                 mimic_stale_warn_ms=800.0,
                 head_hold=True,
                 head_hold_stiffness=20.0,
                 head_hold_damping=2.0,
                 ):
        self.measure_fps = measure_fps
        self.limit_fps = limit_fps
        self.redis_client = None
        try:
            self.redis_client = redis.Redis(host=redis_ip, port=6379, db=redis_db)
            self.redis_pipeline = self.redis_client.pipeline()
        except Exception as e:
            print(f"Error connecting to Redis: {e}")

        self.device = device
        self.policy_path = policy_path
        self.policy = load_onnx_policy(policy_path, device)

        self.model = mujoco.MjModel.from_xml_path(xml_file)
        self.model.opt.timestep = 0.001
        self.data = mujoco.MjData(self.model)

        self.viewer = mjv.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = 0
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 0
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
        self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = 0
        self.viewer.cam.distance = 2.0

        self.robot_spec = get_robot_spec(robot_name)
        self.num_actions = self.robot_spec.num_actions
        self.policy_joint_names = list(self.robot_spec.joint_order_policy)
        self.qpos_indices, self.qvel_indices, self.ctrl_indices = self._build_policy_joint_indices()
        self.policy_joint_ranges = self._build_policy_joint_ranges()
        self.sim_duration = 100000.0
        self.sim_dt = 0.001
        self.sim_decimation = 1 / (policy_frequency * self.sim_dt)
        print(f"sim_decimation: {self.sim_decimation}")

        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.default_dof_pos = self.robot_spec.default_dof_pos.copy()
        self.mujoco_default_dof_pos = self.robot_spec.mujoco_default_qpos.copy()
        self.stiffness = self.robot_spec.stiffness.copy()
        self.damping = self.robot_spec.damping.copy()
        self.torque_limits = self.robot_spec.torque_limits.copy()
        self.action_scale = self.robot_spec.action_scale.copy()
        self.head_hold_joint_names = ["head_yaw_joint", "head_pitch_joint", "head_roll_joint"]
        self.head_hold_enabled = bool(head_hold) and not all(
            joint_name in self.policy_joint_names for joint_name in self.head_hold_joint_names
        )
        if self.head_hold_enabled:
            self.head_hold_qpos_indices, self.head_hold_qvel_indices, self.head_hold_ctrl_indices = (
                self._build_optional_joint_indices(self.head_hold_joint_names)
            )
        else:
            self.head_hold_qpos_indices = np.zeros(0, dtype=np.int32)
            self.head_hold_qvel_indices = np.zeros(0, dtype=np.int32)
            self.head_hold_ctrl_indices = np.zeros(0, dtype=np.int32)
        self.head_hold_target = self._build_qpos_targets(self.head_hold_qpos_indices)
        self.head_hold_stiffness = np.full(
            self.head_hold_qpos_indices.shape[0],
            float(head_hold_stiffness),
            dtype=np.float32,
        )
        self.head_hold_damping = np.full(
            self.head_hold_qvel_indices.shape[0],
            float(head_hold_damping),
            dtype=np.float32,
        )
        self.head_hold_torque_limits = self._build_actuator_force_limits(self.head_hold_ctrl_indices)
        self.action_clip = 10.0
        self.ankle_idx = list(self.robot_spec.ankle_indices)
        self.n_mimic_obs = self.robot_spec.n_mimic_obs
        self.n_proprio = self.robot_spec.n_proprio
        self.n_obs_single = self.robot_spec.n_obs_single
        self.history_len = self.robot_spec.history_len
        self.total_obs_size = self.robot_spec.total_obs_size
        self._validate_policy_io_shape()

        print("Walker Sim2Sim Controller Configuration:")
        print(f"  num_actions: {self.num_actions}")
        print(f"  n_mimic_obs: {self.n_mimic_obs}")
        print(f"  n_proprio: {self.n_proprio}")
        print(f"  n_obs_single: {self.n_obs_single}")
        print(f"  history_len: {self.history_len}")
        print(f"  total_obs_size: {self.total_obs_size}")
        print(f"  action_clip: {self.action_clip}")
        print(
            f"  head_hold: {self.head_hold_enabled} "
            f"({len(self.head_hold_ctrl_indices)} joints, "
            f"kp={head_hold_stiffness}, kd={head_hold_damping})"
        )

        self.proprio_history_buf = deque(maxlen=self.history_len)
        for _ in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_obs_single, dtype=np.float32))
        self.proprio_history_initialized = False

        self.record_video = record_video
        self.record_proprio = record_proprio
        self.proprio_recordings = [] if record_proprio else None
        self.robot_name = robot_name
        if self.redis_client is not None:
            self.redis_client.delete(f"motion_done_{self.robot_name}")
            self.redis_client.set(f"motion_active_{self.robot_name}", "0")
        self.jsonl_log_file = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"{robot_name}_policy_log_{int(time.time())}.jsonl")
            self.jsonl_log_file = open(log_path, "w")
            print(f"  JSONL trajectory log: {log_path}")

        self.last_mimic_obs = DEFAULT_MIMIC_OBS[robot_name].copy()
        self._last_redis_warn_time = 0.0
        self.diag_interval = diag_interval
        self.mimic_stale_warn_ms = mimic_stale_warn_ms
        self._mimic_fetch_count = 0
        self._mimic_change_count = 0
        self._mimic_prev_raw = self.last_mimic_obs.copy()
        self._mimic_last_change_time = time.time()
        self._last_mimic_stale_warn_time = 0.0

    def _validate_policy_io_shape(self):
        input_shape = list(self.policy.session.get_inputs()[0].shape)
        output_shape = list(self.policy.session.get_outputs()[0].shape)

        input_dim = input_shape[-1] if input_shape else None
        output_dim = output_shape[-1] if output_shape else None

        if isinstance(input_dim, int) and input_dim != self.total_obs_size:
            raise ValueError(
                f"Walker policy input has {input_dim} observations, "
                f"but current 30-dof sim2sim config expects {self.total_obs_size}. "
                "Please export a 30-dof student policy."
            )
        if isinstance(output_dim, int) and output_dim != self.num_actions:
            raise ValueError(
                f"Walker policy output has {output_dim} actions, "
                f"but current 30-dof sim2sim config expects {self.num_actions}. "
                "Please export a 30-dof student policy."
            )

    def _redis_flag_is_set(self, key_name):
        if self.redis_client is None:
            return False
        value = self.redis_client.get(key_name)
        return value in (b"1", "1", 1, True)

    def _save_proprio_segment(self):
        if not self.record_proprio or not self.proprio_recordings:
            return

        import pickle

        final_recording_name = build_recording_name_from_motion(
            self.redis_client,
            self.robot_name,
            "walker_proprio_recordings.pkl",
        )
        output_path = build_proprio_output_path(self.policy_path, final_recording_name)
        with open(output_path, 'wb') as f:
            pickle.dump(self.proprio_recordings, f)
        print(f"Proprioceptive motion segment saved as {output_path}")
        self.proprio_recordings = []

    def _handle_motion_done(self):
        if not self._redis_flag_is_set(f"motion_done_{self.robot_name}"):
            return

        self._save_proprio_segment()
        if self.redis_client is not None:
            self.redis_client.delete(f"motion_done_{self.robot_name}")
            self.redis_client.set(f"motion_active_{self.robot_name}", "0")
        print("[bold green]Motion segment finished; sim2sim keeps running and waits for the next motion.[/bold green]")

    def _record_mimic_freshness(self, action_mimic):
        self._mimic_fetch_count += 1
        if not np.array_equal(action_mimic, self._mimic_prev_raw):
            self._mimic_change_count += 1
            self._mimic_last_change_time = time.time()
            self._mimic_prev_raw = action_mimic.copy()

    def _mimic_freshness_stats(self):
        if self._mimic_fetch_count <= 0:
            return 0.0, 0.0
        update_ratio = float(self._mimic_change_count) / float(self._mimic_fetch_count)
        stale_ms = (time.time() - self._mimic_last_change_time) * 1000.0
        return update_ratio, stale_ms

    def _fill_proprio_history(self, obs_full):
        """Prime history with the current observation to match reset-time training inputs."""
        self.proprio_history_buf.clear()
        for _ in range(self.history_len):
            self.proprio_history_buf.append(obs_full.copy())
        self.proprio_history_initialized = True

    def seed_default_action(self):
        """Populate action_body so sim2sim can stand before a motion source starts."""
        if self.redis_client is None:
            return
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_body"], json.dumps(self.last_mimic_obs.tolist()))
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_hand_left"], json.dumps(np.zeros(7).tolist()))
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_hand_right"], json.dumps(np.zeros(7).tolist()))
        self.redis_pipeline.set(self.robot_spec.ros_topics["action_neck"], json.dumps(np.zeros(2).tolist()))
        self.redis_pipeline.execute()
        print(f"Reset Redis key {self.robot_spec.ros_topics['action_body']} to default action.")

    def _build_policy_joint_indices(self):
        qpos_indices = []
        qvel_indices = []
        ctrl_indices = []

        for joint_name in self.policy_joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise ValueError(f"Joint {joint_name} not found in MuJoCo model")

            qpos_indices.append(int(self.model.jnt_qposadr[joint_id]))
            qvel_indices.append(int(self.model.jnt_dofadr[joint_id]))

            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
            if actuator_id < 0:
                raise ValueError(f"Actuator {joint_name} not found in MuJoCo model")
            ctrl_indices.append(int(actuator_id))

        if len(qpos_indices) != self.num_actions:
            raise ValueError(
                f"Policy joint index count mismatch: {len(qpos_indices)} vs num_actions {self.num_actions}"
            )

        return np.asarray(qpos_indices, dtype=np.int32), np.asarray(qvel_indices, dtype=np.int32), np.asarray(ctrl_indices, dtype=np.int32)

    def _build_optional_joint_indices(self, joint_names):
        qpos_indices = []
        qvel_indices = []
        ctrl_indices = []
        missing = []

        for joint_name in joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
            if joint_id < 0 or actuator_id < 0:
                missing.append(joint_name)
                continue

            qpos_indices.append(int(self.model.jnt_qposadr[joint_id]))
            qvel_indices.append(int(self.model.jnt_dofadr[joint_id]))
            ctrl_indices.append(int(actuator_id))

        if missing:
            print(f"Walker head hold skipped missing joints/actuators: {missing}")

        return (
            np.asarray(qpos_indices, dtype=np.int32),
            np.asarray(qvel_indices, dtype=np.int32),
            np.asarray(ctrl_indices, dtype=np.int32),
        )

    def _build_qpos_targets(self, qpos_indices):
        if qpos_indices.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        if self.mujoco_default_dof_pos.shape[0] == self.model.nq:
            return self.mujoco_default_dof_pos[qpos_indices].astype(np.float32)
        return np.zeros(qpos_indices.shape[0], dtype=np.float32)

    def _build_actuator_force_limits(self, ctrl_indices):
        limits = np.full(ctrl_indices.shape[0], np.inf, dtype=np.float32)
        for i, actuator_id in enumerate(ctrl_indices):
            force_limited = bool(self.model.actuator_forcelimited[actuator_id])
            force_range = self.model.actuator_forcerange[actuator_id]
            if force_limited and np.all(np.isfinite(force_range)):
                limits[i] = float(np.max(np.abs(force_range)))
                continue

            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            if joint_id >= 0 and bool(self.model.jnt_actfrclimited[joint_id]):
                joint_force_range = self.model.jnt_actfrcrange[joint_id]
                if np.all(np.isfinite(joint_force_range)):
                    limits[i] = float(np.max(np.abs(joint_force_range)))
        return limits

    def _compute_head_hold_torque(self):
        if not self.head_hold_enabled or self.head_hold_ctrl_indices.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        head_pos = self.data.qpos[self.head_hold_qpos_indices]
        head_vel = self.data.qvel[self.head_hold_qvel_indices]
        torque = (
            (self.head_hold_target - head_pos) * self.head_hold_stiffness
            - head_vel * self.head_hold_damping
        )
        return np.clip(torque, -self.head_hold_torque_limits, self.head_hold_torque_limits)

    def _build_policy_joint_ranges(self):
        ranges = []
        for joint_name in self.policy_joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise ValueError(f"Joint {joint_name} not found in MuJoCo model")
            ranges.append(self.model.jnt_range[joint_id].copy())
        return np.asarray(ranges, dtype=np.float32)

    def _format_top_joint_diagnostics(self, raw_action, pd_target, dof_pos, top_k=6):
        top_indices = np.argsort(-np.abs(raw_action))[:top_k]
        parts = []
        for idx in top_indices:
            low, high = self.policy_joint_ranges[idx]
            limit_tag = ""
            if pd_target[idx] < low or pd_target[idx] > high:
                limit_tag = " target_out_of_range"
            elif dof_pos[idx] < low + 0.05 or dof_pos[idx] > high - 0.05:
                limit_tag = " qpos_near_limit"
            parts.append(
                f"{self.policy_joint_names[idx]}: raw={raw_action[idx]:.2f}, "
                f"target={pd_target[idx]:.2f}, q={dof_pos[idx]:.2f}, "
                f"range=[{low:.2f},{high:.2f}]{limit_tag}"
            )
        return "; ".join(parts)

    def _decode_redis_json(self, redis_value, fallback_value, key_name):
        if redis_value is None:
            now = time.time()
            if now - self._last_redis_warn_time > 1.0:
                print(f"Redis key {key_name} is missing; reusing previous value.")
                self._last_redis_warn_time = now
            return fallback_value.copy()
        try:
            decoded = np.asarray(json.loads(redis_value), dtype=np.float32)
        except (TypeError, ValueError, json.JSONDecodeError):
            now = time.time()
            if now - self._last_redis_warn_time > 1.0:
                print(f"Redis key {key_name} has invalid JSON; reusing previous value.")
                self._last_redis_warn_time = now
            return fallback_value.copy()

        if decoded.shape != fallback_value.shape:
            now = time.time()
            if now - self._last_redis_warn_time > 1.0:
                print(
                    f"Redis key {key_name} shape mismatch: got {decoded.shape}, "
                    f"expected {fallback_value.shape}; reusing previous value."
                )
                self._last_redis_warn_time = now
            return fallback_value.copy()

        return decoded

    def reset_sim(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def reset(self, init_pos):
        init_pos = np.asarray(init_pos, dtype=np.float32)
        qpos = self.model.qpos0.copy()

        if init_pos.shape[0] == self.model.nq:
            qpos[:] = init_pos
        elif init_pos.shape[0] == 7 + self.num_actions:
            qpos[:7] = init_pos[:7]
            qpos[self.qpos_indices] = init_pos[7:]
        elif init_pos.shape[0] == self.num_actions:
            qpos[self.qpos_indices] = init_pos
        else:
            raise ValueError(
                f"Unsupported init_pos length {init_pos.shape[0]} for model.nq={self.model.nq}, "
                f"num_actions={self.num_actions}"
            )

        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def extract_data(self):
        dof_pos = self.data.qpos[self.qpos_indices]
        dof_vel = self.data.qvel[self.qvel_indices]
        quat = self.data.qpos[3:7]
        ang_vel = self.data.qvel[3:6]
        sim_torque = self.data.ctrl[self.ctrl_indices]
        return dof_pos, dof_vel, quat, ang_vel, sim_torque

    def run(self):
        print("Starting Walker sim2sim simulation...")

        if self.record_video:
            import imageio
            mp4_writer = imageio.get_writer('walker_sim2sim.mp4', fps=30)
        else:
            mp4_writer = None

        self.reset_sim()
        self.reset(self.mujoco_default_dof_pos)
        self.proprio_history_initialized = False
        self.seed_default_action()

        steps = int(self.sim_duration / self.sim_dt)
        pbar = tqdm(range(steps), desc="Simulating Walker...")

        initial_obs = np.zeros(self.n_obs_single, dtype=np.float32)
        self.redis_pipeline.set(self.robot_spec.ros_topics["state_body"], json.dumps(initial_obs.tolist()))
        self.redis_pipeline.set(self.robot_spec.ros_topics["state_hand_left"], json.dumps(np.zeros(7).tolist()))
        self.redis_pipeline.set(self.robot_spec.ros_topics["state_hand_right"], json.dumps(np.zeros(7).tolist()))
        self.redis_pipeline.execute()

        measure_fps = self.measure_fps
        fps_measurements = []
        fps_iteration_count = 0
        fps_measurement_target = 1000
        last_policy_time = None

        policy_execution_times = []
        policy_step_count = 0
        policy_fps_print_interval = 100

        pd_target = self.default_dof_pos.copy()

        try:
            for i in pbar:
                t_start = time.time()
                dof_pos, dof_vel, quat, ang_vel, _ = self.extract_data()

                if i % self.sim_decimation == 0:
                    rpy = quatToEuler(quat)
                    obs_body_dof_vel = dof_vel.copy()
                    obs_proprio = np.concatenate([
                        ang_vel * 0.25,
                        rpy[:2],
                        (dof_pos - self.default_dof_pos),
                        obs_body_dof_vel * 0.05,
                        self.last_action,
                    ])

                    state_body = np.concatenate([ang_vel, rpy[:2], dof_pos])

                    self.redis_pipeline.set(self.robot_spec.ros_topics["state_body"], json.dumps(state_body.tolist()))
                    self.redis_pipeline.set(self.robot_spec.ros_topics["state_hand_left"], json.dumps(np.zeros(7).tolist()))
                    self.redis_pipeline.set(self.robot_spec.ros_topics["state_hand_right"], json.dumps(np.zeros(7).tolist()))
                    self.redis_pipeline.set(self.robot_spec.ros_topics["state_neck"], json.dumps(np.zeros(2).tolist()))
                    self.redis_pipeline.set("t_state", int(time.time() * 1000))
                    self.redis_pipeline.execute()

                    keys = [
                        self.robot_spec.ros_topics["action_body"],
                        self.robot_spec.ros_topics["action_hand_left"],
                        self.robot_spec.ros_topics["action_hand_right"],
                        self.robot_spec.ros_topics["action_neck"],
                    ]
                    for key in keys:
                        self.redis_pipeline.get(key)
                    redis_results = self.redis_pipeline.execute()

                    action_mimic = self._decode_redis_json(
                        redis_results[0],
                        self.last_mimic_obs,
                        self.robot_spec.ros_topics["action_body"],
                    )
                    self.last_mimic_obs = action_mimic
                    self._record_mimic_freshness(action_mimic)

                    obs_full = np.concatenate([action_mimic, obs_proprio])
                    if not self.proprio_history_initialized:
                        self._fill_proprio_history(obs_full)
                    obs_hist = np.array(self.proprio_history_buf).flatten()
                    self.proprio_history_buf.append(obs_full)
                    future_obs = action_mimic.copy()
                    obs_buf = np.concatenate([obs_full, obs_hist, future_obs])

                    assert obs_buf.shape[0] == self.total_obs_size, (
                        f"Expected {self.total_obs_size} obs, got {obs_buf.shape[0]}"
                    )

                    obs_tensor = torch.from_numpy(obs_buf).float().unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        raw_action = self.policy(obs_tensor).cpu().numpy().squeeze()
                    raw_action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
                    if raw_action.shape[0] != self.num_actions:
                        raise ValueError(
                            f"Walker policy output has {raw_action.shape[0]} actions, "
                            f"but current 30-dof sim2sim config expects {self.num_actions}. "
                            "Please export a policy trained with num_actions=30."
                        )
                    policy_step_count += 1

                    current_time = time.time()
                    if last_policy_time is not None:
                        policy_interval = current_time - last_policy_time
                        current_policy_fps = 1.0 / policy_interval

                        policy_execution_times.append(policy_interval)

                        if policy_step_count % policy_fps_print_interval == 0:
                            recent_intervals = policy_execution_times[-policy_fps_print_interval:]
                            avg_interval = np.mean(recent_intervals)
                            avg_execution_fps = 1.0 / avg_interval
                            print(
                                f"Policy Execution FPS (last {policy_fps_print_interval} steps): "
                                f"{avg_execution_fps:.2f} Hz (avg interval: {avg_interval*1000:.2f}ms)"
                            )

                        if measure_fps:
                            fps_measurements.append(current_policy_fps)
                            fps_iteration_count += 1

                            if fps_iteration_count == fps_measurement_target:
                                avg_fps = np.mean(fps_measurements)
                                max_fps = np.max(fps_measurements)
                                min_fps = np.min(fps_measurements)
                                std_fps = np.std(fps_measurements)
                                print(
                                    f"\n=== Policy Execution FPS Results (steps "
                                    f"{fps_iteration_count-fps_measurement_target+1}-{fps_iteration_count}) ==="
                                )
                                print(f"Average Policy FPS: {avg_fps:.2f}")
                                print(f"Max Policy FPS: {max_fps:.2f}")
                                print(f"Min Policy FPS: {min_fps:.2f}")
                                print(f"Std Policy FPS: {std_fps:.2f}")
                                print(
                                    f"Expected FPS (from decimation): "
                                    f"{1.0/(self.sim_decimation * self.sim_dt):.2f}"
                                )
                                print("=================================================================================\n")
                                fps_measurements = []
                                fps_iteration_count = 0
                    last_policy_time = current_time

                    self.last_action = raw_action
                    raw_action = np.clip(raw_action, -self.action_clip, self.action_clip)
                    scaled_actions = raw_action * self.action_scale
                    pd_target = scaled_actions + self.default_dof_pos

                    if self.diag_interval > 0 and policy_step_count % self.diag_interval == 0:
                        action_abs = np.abs(self.last_action)
                        mimic_abs = np.abs(action_mimic)
                        pd_delta_abs = np.abs(pd_target - self.default_dof_pos)
                        mimic_update_ratio, mimic_stale_ms = self._mimic_freshness_stats()
                        if mimic_stale_ms > self.mimic_stale_warn_ms:
                            now = time.time()
                            if now - self._last_mimic_stale_warn_time > 1.0:
                                print(
                                    "[bold yellow]WARN[/bold yellow] Redis mimic input appears stale: "
                                    f"stale_ms={mimic_stale_ms:.1f}, update_ratio={mimic_update_ratio:.3f}, "
                                    f"key={self.robot_spec.ros_topics['action_body']}"
                                )
                                self._last_mimic_stale_warn_time = now
                        print(
                            "[bold cyan]WALKER SIM DIAG[/bold cyan] "
                            f"mimic |mean|max={float(np.mean(mimic_abs)):.4f}/{float(np.max(mimic_abs)):.4f}; "
                            f"action |mean|max={float(np.mean(action_abs)):.4f}/{float(np.max(action_abs)):.4f}; "
                            f"pd_delta |mean|max={float(np.mean(pd_delta_abs)):.4f}/{float(np.max(pd_delta_abs)):.4f}; "
                            f"mimic_update_ratio={mimic_update_ratio:.3f}, mimic_stale_ms={mimic_stale_ms:.1f}"
                        )
                        print(
                            "[bold cyan]WALKER JOINT DIAG[/bold cyan] "
                            + self._format_top_joint_diagnostics(self.last_action, pd_target, dof_pos)
                        )

                    if self.jsonl_log_file is not None:
                        log_data = {
                            'timestamp': time.time(),
                            'mode': 'POLICY',
                            'obs': obs_buf.tolist(),
                            'target': pd_target.tolist(),
                            'dof_pos': dof_pos.tolist(),
                            'dof_vel': dof_vel.tolist(),
                            'motion_ref': action_mimic.tolist(),
                            'raw_action': self.last_action.tolist(),
                            'scaled_actions': scaled_actions.tolist(),
                            'sim_time': self.data.time,
                        }
                        self.jsonl_log_file.write(json.dumps(log_data) + "\n")
                        self.jsonl_log_file.flush()

                    pelvis_pos = self.data.xpos[self.model.body("pelvis").id]
                    self.viewer.cam.lookat = pelvis_pos
                    self.viewer.sync()

                    self._handle_motion_done()

                    if mp4_writer is not None:
                        img = self.viewer.read_pixels()
                        mp4_writer.append_data(img)

                    if self.record_proprio and self._redis_flag_is_set(f"motion_active_{self.robot_name}"):
                        proprio_data = {
                            'timestamp': time.time(),
                            'dof_pos': dof_pos.tolist(),
                            'dof_vel': dof_vel.tolist(),
                            'rpy': rpy.tolist(),
                            'ang_vel': ang_vel.tolist(),
                            'target_dof_pos': action_mimic[-30:].tolist(),
                        }
                        self.proprio_recordings.append(proprio_data)

                torque = (pd_target - dof_pos) * self.stiffness - dof_vel * self.damping
                torque = np.clip(torque, -self.torque_limits, self.torque_limits)

                self.data.ctrl[:] = 0.0
                self.data.ctrl[self.ctrl_indices] = torque
                if self.head_hold_enabled:
                    head_hold_torque = self._compute_head_hold_torque()
                    self.data.ctrl[self.head_hold_ctrl_indices] = head_hold_torque
                mujoco.mj_step(self.model, self.data)

                if self.limit_fps:
                    elapsed = time.time() - t_start
                    if elapsed < self.sim_dt:
                        time.sleep(self.sim_dt - elapsed)

        except Exception as e:
            print(f"Error in run: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if mp4_writer is not None:
                mp4_writer.close()
                print("Video saved as walker_sim2sim.mp4")

            self._save_proprio_segment()

            if self.jsonl_log_file is not None:
                self.jsonl_log_file.close()

            if self.viewer:
                self.viewer.close()
            print("Simulation finished.")


def main():
    parser = argparse.ArgumentParser(description='Run Walker policy in sim2sim simulation')
    parser.add_argument('--xml', type=str, default='assets/walker/urdf/walker_tienkung_ei_nofinger.xml')
    parser.add_argument('--policy', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--record_video', action='store_true')
    parser.add_argument('--record_proprio', action='store_true')
    parser.add_argument('--measure_fps', default=0, type=int)
    parser.add_argument('--limit_fps', default=1, type=int)
    parser.add_argument('--policy_frequency', default=50, type=int)
    parser.add_argument('--redis_ip', help='Redis host/IP', default='localhost', type=str)
    parser.add_argument('--redis_db', help='Redis database index (for parallel runs)', default=0, type=int)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--diag_interval', type=int, default=100,
                        help='Diagnostics print interval in policy steps; set 0 to disable')
    parser.add_argument('--mimic_stale_warn_ms', type=float, default=800.0,
                        help='Warn when Redis mimic input has not changed for this many milliseconds')
    parser.add_argument('--disable_head_hold', action='store_true',
                        help='Disable legacy PD hold for Walker head joints when they are not controlled by policy')
    parser.add_argument('--head_hold_stiffness', type=float, default=20.0,
                        help='PD stiffness for uncontrolled Walker head joints')
    parser.add_argument('--head_hold_damping', type=float, default=2.0,
                        help='PD damping for uncontrolled Walker head joints')
    args = parser.parse_args()

    if not os.path.exists(args.policy):
        print(f"Error: Policy file {args.policy} does not exist")
        return
    if not os.path.exists(args.xml):
        print(f"Error: XML file {args.xml} does not exist")
        return

    print("Starting Walker sim2sim controller...")
    print(f"  XML file: {args.xml}")
    print(f"  Policy file: {args.policy}")
    print(f"  Device: {args.device}")
    print(f"  Record video: {args.record_video}")
    print(f"  Record proprio: {args.record_proprio}")
    print(f"  Measure FPS: {args.measure_fps}")
    print(f"  Limit FPS: {args.limit_fps}")
    print(f"  Log dir: {args.log_dir}")
    print(f"  Head hold: {not args.disable_head_hold}")
    controller = WalkerSimController(
        xml_file=args.xml,
        policy_path=args.policy,
        device=args.device,
        record_video=args.record_video,
        record_proprio=args.record_proprio,
        measure_fps=args.measure_fps,
        limit_fps=args.limit_fps,
        policy_frequency=args.policy_frequency,
        redis_ip=args.redis_ip,
        redis_db=args.redis_db,
        log_dir=args.log_dir,
        diag_interval=args.diag_interval,
        mimic_stale_warn_ms=args.mimic_stale_warn_ms,
        head_hold=not args.disable_head_hold,
        head_hold_stiffness=args.head_hold_stiffness,
        head_hold_damping=args.head_hold_damping,
    )
    controller.run()


if __name__ == "__main__":
    main()
