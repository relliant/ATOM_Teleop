#!/usr/bin/env python
import argparse
import time
import redis
import json
import numpy as np
import torch
from rich import print
import os
import mujoco
from mujoco.viewer import launch_passive
import matplotlib.pyplot as plt
from deployment.data_utils.motion_lib import MotionLib
from deployment.data_utils.rot_utils import euler_from_quaternion_torch, quat_rotate_inverse_torch

from deployment.data_utils.params import DEFAULT_MIMIC_OBS
from deployment.configuration import configured_parser, default_config_path


MIMIC_DOF_DIM = {
    "unitree_g1": 29,
    "tienkung": 20,
    "walker": 30,
}

# Must match walker training-time slicing in walker_mimic_teacher.py
# _WALKER_NON_FINGER_DOF_INDICES = list(range(0, 23)) + list(range(35, 42))
MIMIC_DOF_INDEX_MAP = {
    "walker": list(range(0, 23)) + list(range(35, 42)),
}


def normalize_dof_obs(dof_pos: torch.Tensor, robot_type: str) -> torch.Tensor:
    """Normalize motion dof observations to the per-robot dimensionality used by policy input."""
    index_map = MIMIC_DOF_INDEX_MAP.get(robot_type)
    if index_map is not None:
        max_idx = max(index_map)
        if dof_pos.shape[-1] > max_idx:
            return dof_pos[..., index_map]

    target_dim = MIMIC_DOF_DIM.get(robot_type)
    if target_dim is None:
        return dof_pos

    current_dim = dof_pos.shape[-1]
    if current_dim == target_dim:
        return dof_pos

    if current_dim > target_dim:
        return dof_pos[..., :target_dim]

    pad_shape = list(dof_pos.shape)
    pad_shape[-1] = target_dim - current_dim
    pad = torch.zeros(pad_shape, device=dof_pos.device, dtype=dof_pos.dtype)
    return torch.cat([dof_pos, pad], dim=-1)


def align_obs_dim(obs: np.ndarray, target_dim: int) -> np.ndarray:
    """Truncate or zero-pad obs to target_dim for robust fallback interpolation."""
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape[0] == target_dim:
        return obs
    aligned = np.zeros(target_dim, dtype=np.float32)
    copy_len = min(target_dim, obs.shape[0])
    aligned[:copy_len] = obs[:copy_len]
    return aligned


def build_mimic_obs(
    motion_lib: MotionLib,
    t_step: int,
    control_dt: float,
    tar_motion_steps,
    robot_type: str = "g1",
    mask_indicator: bool = False
):
    """
    Build the mimic_obs at time-step t_step, referencing the code in MimicRunner.
    """
    device = motion_lib.device
    # Build times
    motion_times = torch.tensor([t_step * control_dt], device=device).unsqueeze(-1)
    obs_motion_times = tar_motion_steps * control_dt + motion_times
    obs_motion_times = obs_motion_times.flatten()
    
    # Suppose we only have a single motion in the .pkl
    motion_ids = torch.zeros(len(tar_motion_steps), dtype=torch.int, device=device)
    
    # Retrieve motion frames
    root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, local_key_body_pos, root_pos_delta_local, root_rot_delta_local = motion_lib.calc_motion_frame(motion_ids, obs_motion_times)

    # Convert to euler (roll, pitch, yaw)
    roll, pitch, yaw = euler_from_quaternion_torch(root_rot, scalar_first=False)
    roll = roll.reshape(1, -1, 1)
    pitch = pitch.reshape(1, -1, 1)
    yaw = yaw.reshape(1, -1, 1)

    # Transform velocities to root frame
    root_vel_local = quat_rotate_inverse_torch(root_rot, root_vel, scalar_first=False).reshape(1, -1, 3)
    root_ang_vel_local = quat_rotate_inverse_torch(root_rot, root_ang_vel, scalar_first=False).reshape(1, -1, 3)
    root_vel = root_vel.reshape(1, -1, 3)
    root_ang_vel = root_ang_vel.reshape(1, -1, 3)

    root_pos = root_pos.reshape(1, -1, 3)
    dof_pos = dof_pos.reshape(1, -1, dof_pos.shape[-1])
    dof_pos = normalize_dof_obs(dof_pos, robot_type)
    
    # mimic_obs_buf = torch.cat((
    #             root_pos,
    #             roll, pitch, yaw,
    #             # root_vel,
    #             # root_ang_vel,
    #             root_vel_local,
    #             root_ang_vel_local,
    #             dof_pos 
    #         ), dim=-1)[:, 0:1]  # shape (1, 1, ?)
    # print("root_vel_local: ", root_vel_local)
    # Modified for better observability: root_vel_xy + root_pos_z + roll_pitch + yaw_ang_vel + dof_pos
    if mask_indicator:
        mimic_obs_buf = torch.cat((
                    # root position: xy velocity + z position
                    root_vel_local[..., :2], # 2 dims (xy velocity instead of xy position)
                    root_pos[..., 2:3], # 1 dim (z position)
                    # root rotation: roll/pitch + yaw angular velocity
                    roll, pitch, # 2 dims (roll/pitch orientation)
                    root_ang_vel_local[..., 2:3], # 1 dim (yaw angular velocity)
                    dof_pos,
                ), dim=-1)[:, :]  # shape (1, 1, 6 + num_dof)
        # append mask indicator 1
        mask_indicator = torch.ones(1, mimic_obs_buf.shape[1], 1).to(device)
        mimic_obs_buf = torch.cat((mimic_obs_buf, mask_indicator), dim=-1)
    else:
        mimic_obs_buf = torch.cat((
                    # root position: xy velocity + z position
                    root_vel_local[..., :2], # 2 dims (xy velocity instead of xy position)
                    root_pos[..., 2:3], # 1 dim (z position)
                    # root rotation: roll/pitch + yaw angular velocity
                    roll, pitch, # 2 dims (roll/pitch orientation)
                    root_ang_vel_local[..., 2:3], # 1 dim (yaw angular velocity)
                    dof_pos,
                ), dim=-1)[:, :]  # shape (1, 1, 6 + num_dof)

    # print("root height: ", root_pos[..., 2:3].detach().cpu().numpy().squeeze())
    mimic_obs_buf = mimic_obs_buf.reshape(1, -1)
    
    return mimic_obs_buf.detach().cpu().numpy().squeeze(), root_pos.detach().cpu().numpy().squeeze(), \
        root_rot.detach().cpu().numpy().squeeze(), dof_pos.detach().cpu().numpy().squeeze(), \
            root_vel.detach().cpu().numpy().squeeze(), root_ang_vel.detach().cpu().numpy().squeeze()


def main(args, xml_file, robot_base):
    # Remote control state  
    motion_started = False if args.use_remote_control else True
    
    if args.use_remote_control:
        print("[Motion Server] Remote control enabled. Waiting for start signal from robot controller...")

    if args.vis:
        sim_model = mujoco.MjModel.from_xml_path(xml_file)
        sim_data = mujoco.MjData(sim_model)
        viewer = launch_passive(model=sim_model, data=sim_data, show_left_ui=False, show_right_ui=False)
            
    # 1. Connect to Redis
    redis_ip = args.redis_ip
    # redis_client = redis.Redis(host="localhost", port=6379, db=0)
    # redis_client = redis.Redis(host="127.0.0.1", port=6379, db=0)
    # redis_client = redis.Redis(host="192.168.110.24", port=6379, db=0)
    redis_client = redis.Redis(host=redis_ip, port=6379, db=args.redis_db)
    redis_client.ping()

    # Publish current motion file metadata for low-level simulators.
    redis_client.delete(f"motion_done_{args.robot}")
    redis_client.set(f"motion_active_{args.robot}", "1")
    redis_client.set(f"motion_file_path_{args.robot}", os.path.abspath(args.motion_file))


    # 2. Load motion library
    device = "cuda" if torch.cuda.is_available() else "cpu"
    motion_lib = MotionLib(args.motion_file, device=device)
    
    # 3. Prepare the steps array
    tar_motion_steps = [int(x.strip()) for x in args.steps.split(",")]
    tar_motion_steps_tensor = torch.tensor(tar_motion_steps, device=device, dtype=torch.int)

    # 4. Loop over time steps and publish mimic obs
    control_dt = 0.02
    
    # 4.5 Extract start frame for end frame if option is enabled
    start_frame_mimic_obs = None
    if args.send_start_frame_as_end_frame:
        start_frame_mimic_obs, _, _, _, _, _ = build_mimic_obs(
            motion_lib=motion_lib,
            t_step=0,
            control_dt=control_dt,
            tar_motion_steps=tar_motion_steps_tensor,
            robot_type=args.robot
        )
    # compute num_steps based on motion length
    motion_id = torch.tensor([0], device=device, dtype=torch.long)
    motion_length = motion_lib.get_motion_length(motion_id)
    num_steps = int(motion_length / control_dt)
    
    print(f"[Motion Server] Streaming for {num_steps} steps at dt={control_dt:.3f} seconds...")

    default_mimic_obs = np.asarray(DEFAULT_MIMIC_OBS[args.robot], dtype=np.float32).reshape(-1)
    last_mimic_obs = default_mimic_obs.copy()
    
    # Helper function to check remote control signals
    def check_remote_control_signals():
        if not args.use_remote_control:
            return True, False  # motion_active, should_exit
        
        try:
            # Check for start signal (B button from robot controller)
            start_signal = redis_client.get("motion_start_signal")
            start_pressed = start_signal == b"1" if start_signal else False
            
            # Check for exit signal (Select button from robot controller)
            exit_signal = redis_client.get("motion_exit_signal") 
            exit_pressed = exit_signal == b"1" if exit_signal else False
            
            return start_pressed, exit_pressed
        except Exception as e:
            return False, False
    
    if args.use_remote_control:
        # reset start and exit signal to 0
        redis_client.set("motion_start_signal", "0")
        redis_client.set("motion_exit_signal", "0")
    
    try:
        # for t_step in range(num_steps):
        t_step = 0
        while True:
            t0 = time.time()
            
            # Handle remote control logic
            if args.use_remote_control:
                # Check remote control signals
                start_pressed, exit_pressed = check_remote_control_signals()

                if exit_pressed:
                    print("[Motion Server] Exit signal received, stopping...")
                    break
                    
                if not motion_started and start_pressed:
                    print("[Motion Server] Start signal received, beginning motion...")
                    motion_started = True
                elif not motion_started:
                    # Keep sending default pose while waiting for start signal
                    idle_mimic_obs = start_frame_mimic_obs if args.send_start_frame_as_end_frame and start_frame_mimic_obs is not None else default_mimic_obs
                    idle_mimic_obs = align_obs_dim(idle_mimic_obs, default_mimic_obs.shape[0])
                    redis_client.set(f"action_body_{args.robot}", json.dumps(idle_mimic_obs.tolist()))

                    # Sleep and continue to next iteration
                    elapsed = time.time() - t0
                    if elapsed < control_dt:
                        time.sleep(control_dt - elapsed)
                    continue

            # Build a mimic obs from the motion library
            mimic_obs, root_pos, root_rot, dof_pos, root_vel, root_ang_vel = build_mimic_obs(
                motion_lib=motion_lib,
                t_step=t_step,
                control_dt=control_dt,
                tar_motion_steps=tar_motion_steps_tensor,
                robot_type=args.robot
            )   
            
            # Convert to JSON (list) to put into Redis
            mimic_obs = align_obs_dim(mimic_obs, default_mimic_obs.shape[0])
            mimic_obs_list = mimic_obs.tolist() if mimic_obs.ndim == 1 else mimic_obs.flatten().tolist()
            redis_client.set(f"action_body_{args.robot}", json.dumps(mimic_obs_list))
            last_mimic_obs = mimic_obs
            
            # Print or log it
            print(f"Step {t_step:4d} => mimic_obs shape = {mimic_obs.shape} published...", end="\r")

            if args.vis:
                sim_data.qpos[:3] = root_pos
                # filp rot
                # root_rot = root_rot[[1,2,3,0]]
                root_rot = root_rot[[3,0,1,2]]
                sim_data.qpos[3:7] = root_rot
                sim_data.qpos[7:] = dof_pos
                mujoco.mj_forward(sim_model, sim_data)
                robot_base_pos = sim_data.xpos[sim_model.body(robot_base).id]
                viewer.cam.lookat = robot_base_pos
                # set distance to pelvis
                viewer.cam.distance = 2.0
                viewer.sync()
            
            t_step += 1
            if t_step >= num_steps:
                break
            # Sleep to maintain real-time pace
            elapsed = time.time() - t0
            if elapsed < control_dt:
                time.sleep(control_dt - elapsed)
    
      
    except Exception as e:
        print(f"[Motion Server] Error: {e}")
        print("[Motion Server] Keyboard interrupt. Interpolating to default mimic_obs...")
        # do linear interpolation to the last mimic_obs
        time_back_to_default = 2.0
        target_mimic_obs = start_frame_mimic_obs if args.send_start_frame_as_end_frame and start_frame_mimic_obs is not None else default_mimic_obs
        target_mimic_obs = align_obs_dim(target_mimic_obs, default_mimic_obs.shape[0])
        last_mimic_obs = align_obs_dim(last_mimic_obs, default_mimic_obs.shape[0])
        for i in range(int(time_back_to_default / control_dt)):
            interp_mimic_obs = last_mimic_obs + (target_mimic_obs - last_mimic_obs) * (i / (time_back_to_default / control_dt))
            redis_client.set(f"action_body_{args.robot}", json.dumps(interp_mimic_obs.tolist()))
            time.sleep(control_dt)
        redis_client.set(f"action_body_{args.robot}", json.dumps(target_mimic_obs.tolist()))
        last_mimic_obs = target_mimic_obs
        if args.vis and 'viewer' in dir():
            viewer.close()
        time.sleep(0.5)
        exit()
    finally:
        print("[Motion Server] Exiting...Interpolating to default mimic_obs...")
        # do linear interpolation to the last mimic_obs
        time_back_to_default = 2.0
        target_mimic_obs = start_frame_mimic_obs if args.send_start_frame_as_end_frame and start_frame_mimic_obs is not None else default_mimic_obs
        target_mimic_obs = align_obs_dim(target_mimic_obs, default_mimic_obs.shape[0])
        last_mimic_obs = align_obs_dim(last_mimic_obs, default_mimic_obs.shape[0])
        for i in range(int(time_back_to_default / control_dt)):
            interp_mimic_obs = last_mimic_obs + (target_mimic_obs - last_mimic_obs) * (i / (time_back_to_default / control_dt))
            redis_client.set(f"action_body_{args.robot}", json.dumps(interp_mimic_obs.tolist()))
            time.sleep(control_dt)
        redis_client.set(f"action_body_{args.robot}", json.dumps(target_mimic_obs.tolist()))
        last_mimic_obs = target_mimic_obs
        redis_client.set(f"motion_active_{args.robot}", "0")
        # Signal sim2sim that this motion segment is complete.
        redis_client.set(f"motion_done_{args.robot}", "1")
        if args.vis and 'viewer' in dir():
            viewer.close()
        time.sleep(0.5)
        exit()
    

if __name__ == "__main__":
    parser = configured_parser(
        "Stream a retargeted motion file to the sim2sim Redis action key.",
        default_config_path("tools/motion_server.yaml"),
        required_keys=(
            "robot", "steps", "vis", "use_remote_control",
            "send_start_frame_as_end_frame", "redis_ip", "redis_db",
        ),
    )
    parser.add_argument("--motion_file", type=str, default=None, help="Path to a motion PKL or YAML manifest")
    parser.add_argument("--robot", type=str, choices=["unitree_g1", "tienkung", "walker"])
    parser.add_argument("--steps", type=str)
    parser.add_argument("--vis", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use_remote_control", action=argparse.BooleanOptionalAction)
    parser.add_argument("--send_start_frame_as_end_frame", action=argparse.BooleanOptionalAction)
    parser.add_argument("--redis_ip", type=str)
    parser.add_argument("--redis_db", type=int)
    args = parser.parse_args()

    if not args.motion_file:
        parser.error("--motion_file is required (or set motion_file in the YAML config)")
    

    print("Robot type: ", args.robot)
    print("Motion file: ", args.motion_file)
    print("Steps: ", args.steps)
    
    HERE = os.path.dirname(os.path.abspath(__file__))
    
    if args.robot == "unitree_g1":
        xml_file = f"{HERE}/../../assets/g1/g1_mocap_29dof.xml"
        robot_base = "pelvis"
    elif args.robot == "tienkung":
        xml_file = f"{HERE}/../../assets/tienkung/mjcf/tienkung.xml"
        robot_base = "pelvis"
    elif args.robot == "walker":
        xml_file = f"{HERE}/../../assets/walker/urdf/walker_tienkung_ei_nofinger.xml"
        robot_base = "pelvis"
    else:
        raise ValueError(f"robot type {args.robot} not supported")
    
    
    main(args, xml_file, robot_base)
