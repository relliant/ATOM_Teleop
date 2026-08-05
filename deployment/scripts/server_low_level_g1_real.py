#!/usr/bin/env python3
import argparse
import time
import json
import numpy as np
import torch
import redis
from collections import deque
from deployment.robot_control.g1_wrapper import G1RealWorldEnv
from deployment.robot_control.config import Config
import os
from deployment.data_utils.rot_utils import quatToEuler
from deployment.data_utils.params import DEFAULT_MIMIC_OBS
from deployment.policy_runtime import load_onnx_policy
from deployment.robot_specs import get_robot_spec


class EMASmoother:
    def __init__(self, alpha=0.1, initial_value=None):
        self.alpha = alpha
        self.initialized = False
        self.smoothed_value = initial_value

    def smooth(self, new_value):
        if not self.initialized:
            self.smoothed_value = new_value.copy() if hasattr(new_value, 'copy') else new_value
            self.initialized = True
            return self.smoothed_value
        self.smoothed_value = self.alpha * new_value + (1 - self.alpha) * self.smoothed_value
        return self.smoothed_value

    def reset(self):
        self.initialized = False
        self.smoothed_value = None


class RealTimePolicyController(object):
    def __init__(self,
                 policy_path,
                 config_path,
                 device='cuda',
                 net='eno1',
                 record_proprio=False,
                 smooth_body=0.0):
        self.redis_client = None
        try:
            self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
            self.redis_pipeline = self.redis_client.pipeline()
        except Exception as e:
            print(f"Error connecting to Redis: {e}")
            exit()

        self.config = Config(config_path)
        self.env = G1RealWorldEnv(net=net, config=self.config)

        self.device = device
        self.policy = load_onnx_policy(policy_path, device)
        self.robot_spec = get_robot_spec("unitree_g1")

        self.num_actions = self.robot_spec.num_actions
        self.default_dof_pos = self.config.default_angles
        self.ang_vel_scale = 0.25
        self.dof_vel_scale = 0.05
        self.dof_pos_scale = 1.0
        self.ankle_idx = list(self.robot_spec.ankle_indices)
        self.n_mimic_obs = self.robot_spec.n_mimic_obs
        self.n_proprio = self.robot_spec.n_proprio
        self.n_obs_single = self.robot_spec.n_obs_single
        self.history_len = self.robot_spec.history_len
        self.total_obs_size = self.robot_spec.total_obs_size

        print(f"TWIST2 Real Controller Configuration:")
        print(f"  n_mimic_obs: {self.n_mimic_obs}")
        print(f"  n_proprio: {self.n_proprio}")
        print(f"  n_obs_single: {self.n_obs_single}")
        print(f"  history_len: {self.history_len}")
        print(f"  total_obs_size: {self.total_obs_size}")

        self.proprio_history_buf = deque(maxlen=self.history_len)
        for _ in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_obs_single, dtype=np.float32))

        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.last_mimic_obs = DEFAULT_MIMIC_OBS["unitree_g1"].copy()
        self._last_redis_warn_time = 0.0

        self.control_dt = self.config.control_dt
        self.action_scale = self.config.action_scale

        self.record_proprio = record_proprio
        self.proprio_recordings = [] if record_proprio else None

        self.smooth_body = smooth_body
        if smooth_body > 0.0:
            self.body_smoother = EMASmoother(alpha=smooth_body)
            print(f"Body action smoothing enabled with alpha={smooth_body}")
        else:
            self.body_smoother = None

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

    def reset_robot(self):
        print("Press START on remote to move to default position ...")
        self.env.move_to_default_pos()

        print("Now in default position, press A to continue ...")
        self.env.default_pos_state()

        print("Robot will hold default pos. If needed, do other checks here.")

    def run(self):
        self.reset_robot()
        print("Begin main TWIST2 policy loop. Press [Select] on remote to exit.")

        try:
            while True:
                t_start = time.time()

                controller_input = self.env.read_controller_input()
                if self.redis_client:
                    b_pressed = controller_input.keys == self.env.controller_mapping["B"]
                    self.redis_client.set("motion_start_signal", "1" if b_pressed else "0")

                    select_pressed = controller_input.keys == self.env.controller_mapping["select"]
                    self.redis_client.set("motion_exit_signal", "1" if select_pressed else "0")

                if controller_input.keys == self.env.controller_mapping["select"]:
                    print("Select pressed, exiting main loop.")
                    break

                dof_pos, dof_vel, quat, ang_vel, dof_temp, dof_tau, dof_vol = self.env.get_robot_state()
                rpy = quatToEuler(quat)

                obs_dof_vel = dof_vel.copy()
                obs_dof_vel[self.ankle_idx] = 0.0

                obs_proprio = np.concatenate([
                    ang_vel * self.ang_vel_scale,
                    rpy[:2],
                    (dof_pos - self.default_dof_pos) * self.dof_pos_scale,
                    obs_dof_vel * self.dof_vel_scale,
                    self.last_action,
                ])

                state_body = np.concatenate([
                    ang_vel,
                    rpy[:2],
                    dof_pos,
                ])

                self.redis_pipeline.set(self.robot_spec.ros_topics["state_body"], json.dumps(state_body.tolist()))
                self.redis_pipeline.set("t_state", int(time.time() * 1000))
                self.redis_pipeline.execute()

                self.redis_pipeline.get(self.robot_spec.ros_topics["action_body"])
                redis_results = self.redis_pipeline.execute()
                action_mimic = self._decode_redis_json(
                    redis_results[0],
                    self.last_mimic_obs,
                    self.robot_spec.ros_topics["action_body"],
                )
                self.last_mimic_obs = action_mimic

                if self.body_smoother is not None:
                    action_mimic = self.body_smoother.smooth(action_mimic)

                obs_full = np.concatenate([action_mimic, obs_proprio])
                obs_hist = np.array(self.proprio_history_buf).flatten()
                self.proprio_history_buf.append(obs_full)
                future_obs = action_mimic.copy()
                obs_buf = np.concatenate([obs_full, obs_hist, future_obs])

                assert obs_buf.shape[0] == self.total_obs_size, f"Expected {self.total_obs_size} obs, got {obs_buf.shape[0]}"

                obs_tensor = torch.from_numpy(obs_buf).float().unsqueeze(0).to(self.device)
                with torch.no_grad():
                    raw_action = self.policy(obs_tensor).cpu().numpy().squeeze()

                self.last_action = raw_action.copy()
                raw_action = np.clip(raw_action, -10.0, 10.0)
                target_dof_pos = self.default_dof_pos + raw_action * self.action_scale

                kp_scale = 1.0
                kd_scale = 1.0
                self.env.send_robot_action(target_dof_pos, kp_scale, kd_scale)

                elapsed = time.time() - t_start
                if elapsed < self.control_dt:
                    time.sleep(self.control_dt - elapsed)

                if self.record_proprio:
                    proprio_data = {
                        'timestamp': time.time(),
                        'body_dof_pos': dof_pos.tolist(),
                        'target_dof_pos': action_mimic.tolist()[-self.num_actions:],
                        'temperature': dof_temp.tolist(),
                        'tau': dof_tau.tolist(),
                        'voltage': dof_vol.tolist(),
                    }
                    self.proprio_recordings.append(proprio_data)

        except Exception as e:
            print(f"Error in main loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.record_proprio and self.proprio_recordings:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f'logs/twist2_real_recordings_{timestamp}.json'
                with open(filename, 'w') as f:
                    json.dump(self.proprio_recordings, f)
                print(f"Proprioceptive recordings saved as {filename}")

            self.env.close()
            print("TWIST2 real controller finished.")


def main():
    parser = argparse.ArgumentParser(description='Run TWIST2 policy on real G1 robot')
    parser.add_argument('--policy', type=str, required=True,
                        help='Path to TWIST2 ONNX policy file')
    parser.add_argument('--config', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'robot_control', 'configs', 'g1.yaml'),
                        help='Path to robot configuration file')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run policy on (cuda/cpu)')
    parser.add_argument('--net', type=str, default='wlp0s20f3',
                        help='Network interface for robot communication')
    parser.add_argument('--record_proprio', action='store_true',
                        help='Record proprioceptive data')
    parser.add_argument('--smooth_body', type=float, default=0.0,
                        help='Smoothing factor for body actions (0.0=no smoothing, 1.0=maximum smoothing)')

    args = parser.parse_args()

    if not os.path.exists(args.policy):
        print(f"Error: Policy file {args.policy} does not exist")
        return

    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} does not exist")
        return

    print(f"Starting TWIST2 real robot controller...")
    print(f"  Policy file: {args.policy}")
    print(f"  Config file: {args.config}")
    print(f"  Device: {args.device}")
    print(f"  Network interface: {args.net}")
    print(f"  Record proprio: {args.record_proprio}")
    print(f"  Smooth body: {args.smooth_body}")

    print("\n" + "="*50)
    print("SAFETY WARNING:")
    print("You are about to run a policy on a real robot.")
    print("Make sure the robot is in a safe environment.")
    print("Press Ctrl+C to stop at any time.")
    print("Use the remote controller [Select] button to exit.")
    print("="*50 + "\n")

    controller = RealTimePolicyController(
        policy_path=args.policy,
        config_path=args.config,
        device=args.device,
        net=args.net,
        record_proprio=args.record_proprio,
        smooth_body=args.smooth_body,
    )

    controller.run()


if __name__ == "__main__":
    main()
