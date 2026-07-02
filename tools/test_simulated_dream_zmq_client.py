#!/usr/bin/env python3
"""Smoke-test the simulated OmniGibson DREAM ZMQ hardware server."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

DREAM_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = DREAM_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from dream.agent.zmq_client import RobotZmqClient
from dream.core.parameters import get_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward", type=float, default=0.35, help="Forward smoke-test motion in metres.")
    parser.add_argument("--turn", type=float, default=0.0, help="Yaw delta for the smoke-test motion in radians.")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--recv-port", type=int, default=4401)
    parser.add_argument("--send-port", type=int, default=4402)
    parser.add_argument("--recv-state-port", type=int, default=4403)
    parser.add_argument("--recv-servo-port", type=int, default=4404)
    parser.add_argument("--observation-timeout", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parameters = get_parameters("dream_config.yaml")
    robot = RobotZmqClient(
        robot_ip="",
        recv_port=args.recv_port,
        send_port=args.send_port,
        recv_state_port=args.recv_state_port,
        recv_servo_port=args.recv_servo_port,
        parameters=parameters,
        use_remote_computer=False,
        enable_rerun_server=False,
        start_immediately=False,
    )
    started = robot.start()
    if not started:
        robot.stop()
        raise SystemExit(
            "[smoke] FAIL: RobotZmqClient connected sockets but did not receive "
            "state+servo during startup. Run tools/probe_simulated_dream_zmq_streams.py "
            "to see which stream is missing."
        )
    try:
        obs = None
        t0 = time.time()
        while obs is None and time.time() - t0 < args.observation_timeout:
            with robot._obs_lock:
                obs = robot._obs
            if obs is None:
                time.sleep(0.05)
        if obs is None:
            raise SystemExit(
                "[smoke] FAIL: received state+servo, but no full RGB-D observation "
                f"within {args.observation_timeout:.1f}s."
            )
        state = robot.get_base_in_map_xyt()
        print("[smoke] initial obs_id:", obs.obs_id)
        print("[smoke] rgb shape:", None if obs.rgb is None else obs.rgb.shape)
        print("[smoke] depth shape:", None if obs.depth is None else obs.depth.shape)
        print("[smoke] camera K:\n", obs.camera_K)
        print("[smoke] initial base xyt:", np.array2string(state, precision=3))

        goal = state.copy()
        goal[0] += args.forward * np.cos(state[2])
        goal[1] += args.forward * np.sin(state[2])
        goal[2] += args.turn
        print("[smoke] sending base_to:", np.array2string(goal, precision=3))
        robot.base_to(goal, relative=False, blocking=True, timeout=args.timeout, reliable=True)

        final_state = robot.get_base_in_map_xyt()
        final_obs = robot.get_observation()
        print("[smoke] final obs_id:", final_obs.obs_id)
        print("[smoke] final base xyt:", np.array2string(final_state, precision=3))
        print("[smoke] at_goal:", robot.at_goal())
        print("[smoke] PASS: RobotZmqClient received simulated observations and completed one base command.")
    finally:
        robot.stop()


if __name__ == "__main__":
    main()
