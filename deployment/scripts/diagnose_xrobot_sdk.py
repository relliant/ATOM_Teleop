#!/usr/bin/env python3
import argparse
import subprocess
import time

from rich import print
import xrobotoolkit_sdk as xrt


def maybe_start_service(args):
    if not args.start_service:
        return
    subprocess.Popen(["bash", args.service_script])
    print(f"[bold green]Started XRoboToolkit service[/bold green]: {args.service_script}")
    time.sleep(args.service_warmup)


def main():
    parser = argparse.ArgumentParser(description="Diagnose raw XRoboToolkit Python SDK input.")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--rate", type=float, default=5.0)
    parser.add_argument("--start_service", action="store_true")
    parser.add_argument("--service_script", type=str, default="/opt/apps/roboticsservice/runService.sh")
    parser.add_argument("--service_warmup", type=float, default=1.0)
    args = parser.parse_args()

    maybe_start_service(args)
    xrt.init()
    print("[bold cyan]XRoboToolkit SDK initialized[/bold cyan]")
    print("[dim]Press triggers/menu/buttons while this runs.[/dim]")

    start_time = time.time()
    last_timestamp = None
    timestamp_changes = 0
    samples = 0

    try:
        while time.time() - start_time < args.duration:
            timestamp = int(xrt.get_time_stamp_ns())
            body_ok = bool(xrt.is_body_data_available())
            body_timestamp = int(xrt.get_body_timestamp_ns())
            if last_timestamp is not None and timestamp != last_timestamp:
                timestamp_changes += 1
            last_timestamp = timestamp
            samples += 1

            print(
                "[bold cyan]XRT RAW[/bold cyan] "
                f"timestamp={timestamp}; body={body_ok}; body_ts={body_timestamp}; "
                f"LT/RT={float(xrt.get_left_trigger()):.3f}/{float(xrt.get_right_trigger()):.3f}; "
                f"LG/RG={float(xrt.get_left_grip()):.3f}/{float(xrt.get_right_grip()):.3f}; "
                f"LMenu/RMenu={bool(xrt.get_left_menu_button())}/{bool(xrt.get_right_menu_button())}; "
                f"A/B/X/Y={bool(xrt.get_A_button())}/{bool(xrt.get_B_button())}/"
                f"{bool(xrt.get_X_button())}/{bool(xrt.get_Y_button())}"
            )
            time.sleep(max(1.0 / args.rate, 0.001))
    finally:
        xrt.close()

    print("[bold cyan]" + "=" * 72 + "[/bold cyan]")
    if timestamp_changes == 0:
        print(
            "[bold red]No SDK timestamp changes detected.[/bold red] "
            "This Python process did not receive controller/headset state packets."
        )
        print(
            "Focus on XRoboToolkit PC service/PICO connection or multiple service instances, "
            "not on teleop state-machine code."
        )
    else:
        print(
            f"[bold green]SDK timestamp changed {timestamp_changes} times across {samples} samples.[/bold green]"
        )
        print("If triggers/buttons still stay false, the issue is button-field mapping or PICO app permissions.")


if __name__ == "__main__":
    main()
