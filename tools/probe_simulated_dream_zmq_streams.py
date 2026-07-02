#!/usr/bin/env python3
"""Probe raw DREAM simulation ZMQ streams without RobotZmqClient."""

from __future__ import annotations

import argparse
import time
from typing import Any

import zmq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--obs-port", type=int, default=4401)
    parser.add_argument("--state-port", type=int, default=4403)
    parser.add_argument("--servo-port", type=int, default=4404)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser.parse_args()


def make_sub(context: zmq.Context, address: str):
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.CONFLATE, 1)
    socket.connect(address)
    return socket


def summarize_message(name: str, message: dict[str, Any]) -> None:
    keys = sorted(message.keys())
    print(f"[probe] {name}: received keys={keys}")
    if "obs_id" in message:
        print(f"[probe] {name}: obs_id={message.get('obs_id')} just_pose_graph={message.get('just_pose_graph')}")
    if "state_step" in message:
        print(
            f"[probe] {name}: state_step={message.get('state_step')} "
            f"step={message.get('step')} at_goal={message.get('at_goal')} "
            f"mode={message.get('control_mode')}"
        )
    if "rgb" in message:
        rgb = message.get("rgb")
        print(f"[probe] {name}: rgb_payload_type={type(rgb).__name__} size={getattr(rgb, 'size', len(rgb) if rgb is not None else None)}")
    if "depth" in message:
        depth = message.get("depth")
        print(f"[probe] {name}: depth_payload_type={type(depth).__name__} size={getattr(depth, 'size', len(depth) if depth is not None else None)}")


def main() -> None:
    args = parse_args()
    context = zmq.Context()
    sockets = {
        "obs": make_sub(context, f"tcp://{args.host}:{args.obs_port}"),
        "state": make_sub(context, f"tcp://{args.host}:{args.state_port}"),
        "servo": make_sub(context, f"tcp://{args.host}:{args.servo_port}"),
    }
    poller = zmq.Poller()
    for socket in sockets.values():
        poller.register(socket, zmq.POLLIN)

    remaining = set(sockets)
    deadline = time.time() + args.timeout
    print("[probe] waiting for obs/state/servo streams...")
    while remaining and time.time() < deadline:
        events = dict(poller.poll(timeout=250))
        for name, socket in sockets.items():
            if name not in remaining or socket not in events:
                continue
            message = socket.recv_pyobj()
            summarize_message(name, message)
            remaining.remove(name)

    for name in sorted(remaining):
        print(f"[probe] MISSING: no {name} message within {args.timeout:.1f}s")

    for socket in sockets.values():
        socket.close(linger=0)
    context.term()

    if remaining:
        raise SystemExit(1)
    print("[probe] PASS: received obs, state, and servo streams.")


if __name__ == "__main__":
    main()
