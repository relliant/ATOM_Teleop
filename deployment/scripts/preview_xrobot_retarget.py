#!/usr/bin/env python3
import argparse
import signal
import time

import numpy as np
from rich import print
import xrobotoolkit_sdk as xrt

from general_motion_retargeting import (
    GeneralMotionRetargeting as GMR,
    RobotMotionViewer,
    XRobotStreamer,
)


RUNNING = True
UPPER_BODY_HUMAN_BODIES = {
    "Pelvis",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
}


def handle_signal(signum, _frame):
    global RUNNING
    print(f"\n[bold yellow]Received signal {signum}, shutting down...[/bold yellow]")
    RUNNING = False


def wait_for_xrobot_body(timeout):
    print("[bold cyan]Waiting for XRoboToolkit body data...[/bold cyan]")
    start_time = time.time()
    last_print_time = 0.0
    last_timestamp = None
    timestamp_changed = False

    while RUNNING:
        body_ok = bool(xrt.is_body_data_available())
        timestamp = int(xrt.get_time_stamp_ns())
        timestamp_changed = timestamp_changed or (last_timestamp is not None and timestamp != last_timestamp)
        last_timestamp = timestamp

        if body_ok:
            print("[bold green]XRoboToolkit body data ready.[/bold green]")
            return True

        now = time.time()
        if now - last_print_time >= 1.0:
            print(
                "[bold yellow]Waiting for body data[/bold yellow] "
                f"elapsed={now - start_time:.1f}s; timestamp={timestamp}; "
                f"timestamp_changed={timestamp_changed}"
            )
            last_print_time = now

        if timeout > 0 and now - start_time > timeout:
            print("[bold red]Timed out waiting for XRoboToolkit body data.[/bold red]")
            return False

        time.sleep(0.1)

    return False


def filter_retarget_tasks(retargeter, scope):
    if scope == "full_body":
        return

    retargeter.tasks1 = [
        task
        for body_name, task in retargeter.human_body_to_task1.items()
        if body_name in UPPER_BODY_HUMAN_BODIES
    ]
    retargeter.tasks2 = [
        task
        for body_name, task in retargeter.human_body_to_task2.items()
        if body_name in UPPER_BODY_HUMAN_BODIES
    ]
    print(
        "[bold cyan]Retarget task scope[/bold cyan]: "
        f"[green]{scope}[/green] "
        f"(tasks1={len(retargeter.tasks1)}, tasks2={len(retargeter.tasks2)})"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preview live XRobot retargeting in MuJoCo without commanding the real robot."
    )
    parser.add_argument("--robot", choices=["unitree_g1", "tienkung", "walker"], default="walker")
    parser.add_argument("--actual_human_height", type=float, default=1.6)
    parser.add_argument("--target_fps", type=int, default=50)
    parser.add_argument("--xrobot_sdk_warmup", type=float, default=2.0)
    parser.add_argument("--xrobot_wait_timeout", type=float, default=0.0)
    parser.add_argument("--offset_to_ground", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show_human", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show_human_body_name", action="store_true")
    parser.add_argument("--measure_fps", action="store_true")
    parser.add_argument(
        "--retarget_scope",
        choices=["upper_body", "full_body"],
        default="upper_body",
        help="Use upper-body tasks for Walker arm debugging, or all IK tasks for full-body checks.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    streamer = XRobotStreamer()
    if args.xrobot_sdk_warmup > 0:
        print(f"[bold cyan]Waiting for XRoboToolkit SDK warmup[/bold cyan]: {args.xrobot_sdk_warmup:.1f}s")
        time.sleep(args.xrobot_sdk_warmup)

    if not wait_for_xrobot_body(args.xrobot_wait_timeout):
        xrt.close()
        return

    retargeter = GMR(
        src_human="xrobot",
        tgt_robot=args.robot,
        actual_human_height=args.actual_human_height,
    )
    filter_retarget_tasks(retargeter, args.retarget_scope)
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=args.target_fps,
        transparent_robot=0,
    )

    print("[bold cyan]" + "=" * 72 + "[/bold cyan]")
    print(f"[bold green]Previewing live XRobot retargeting[/bold green]: [cyan]{args.robot}[/cyan]")
    print("[bold yellow]This script only opens MuJoCo viewer and does not publish robot commands.[/bold yellow]")
    print("[bold cyan]" + "=" * 72 + "[/bold cyan]")

    frame_count = 0
    last_fps_time = time.time()
    last_qpos = None
    last_human_data = None

    try:
        while RUNNING:
            smplx_data, _, _, _, _ = streamer.get_current_frame()
            if smplx_data is None:
                if last_qpos is not None:
                    viewer.step(
                        root_pos=last_qpos[:3],
                        root_rot=last_qpos[3:7],
                        dof_pos=last_qpos[7:],
                        human_motion_data=last_human_data if args.show_human else None,
                        show_human_body_name=args.show_human_body_name,
                        rate_limit=True,
                    )
                else:
                    time.sleep(0.01)
                continue

            qpos = retargeter.retarget(smplx_data, offset_to_ground=args.offset_to_ground)
            last_qpos = qpos.copy()
            last_human_data = retargeter.scaled_human_data

            viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retargeter.scaled_human_data if args.show_human else None,
                show_human_body_name=args.show_human_body_name,
                human_point_scale=0.08,
                human_pos_offset=np.array([1.0, 0.0, 0.0]),
                rate_limit=True,
                follow_camera=True,
            )

            if args.measure_fps:
                frame_count += 1
                now = time.time()
                if now - last_fps_time >= 2.0:
                    print(f"[bold blue]Preview FPS[/bold blue]: [cyan]{frame_count / (now - last_fps_time):.1f}[/cyan]")
                    frame_count = 0
                    last_fps_time = now
    finally:
        viewer.close()
        xrt.close()


if __name__ == "__main__":
    main()
