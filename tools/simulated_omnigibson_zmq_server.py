#!/usr/bin/env python3
"""Serve an OmniGibson robot as a minimal DREAM hardware-side ZMQ endpoint.

This is the first closed-loop simulation adapter. It mirrors the DREAM ROS2
bridge socket protocol closely enough for RobotZmqClient to connect, receive
RGB-D/state/servo observations, and send base navigation commands.

The implementation intentionally starts with ground-truth simulator poses:
map == OmniGibson world, tracking == robot base. Manipulation commands are
accepted as no-ops so navigation-only experiments do not block on gripper or arm
hardware.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import torch as th
from scipy.spatial.transform import Rotation

DREAM_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = DREAM_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

SUPPORTED_ROBOT_MODELS = {"fetch", "freight", "husky", "locobot", "turtlebot"}
BASE_INDEX = [0, 1, 2]
ARM_INDEX = [3, 4, 5, 6, 7, 8]
GRIPPER_INDEX = [9]
ROBOT_JOINTS = [
    "base_x",
    "base_y",
    "base_theta",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "gripper",
]
LOOK_FRONT = [0, -45, -90, 0, 105, 0]


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def look_at_quat_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - position
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        forward = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        forward = forward / norm

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    z_axis = -forward
    x_axis = np.cross(forward, world_up)
    x_axis = x_axis / max(np.linalg.norm(x_axis), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(np.linalg.norm(y_axis), 1e-8)

    rot = np.stack([x_axis, y_axis, z_axis], axis=1)
    return Rotation.from_matrix(rot).as_quat().astype(np.float32)


def yaw_quat_base(yaw: float) -> np.ndarray:
    return Rotation.from_euler("z", yaw).as_quat().astype(np.float32)


def matrix_from_pose(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix().astype(np.float32)
    pose[:3, 3] = np.asarray(position, dtype=np.float32)
    return pose


def camera_pose_opengl_to_opencv(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    t_world_gl = np.eye(4, dtype=np.float64)
    t_world_gl[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix()
    t_world_gl[:3, 3] = np.asarray(position, dtype=np.float64)
    gl_from_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    return (t_world_gl @ gl_from_cv).astype(np.float32)


def robot_camera_pose_from_base(
    base_position: np.ndarray,
    base_yaw: float,
    *,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_quat = yaw_quat_base(base_yaw)
    base_rot = Rotation.from_quat(base_quat).as_matrix().astype(np.float32)
    mount_offset = np.array(
        [camera_forward_offset, camera_lateral_offset, camera_height],
        dtype=np.float32,
    )
    camera_pos = np.asarray(base_position, dtype=np.float32) + base_rot @ mount_offset
    look_direction = base_rot @ np.array(
        [look_ahead, 0.0, math.tan(math.radians(pitch_deg)) * look_ahead],
        dtype=np.float32,
    )
    camera_quat = look_at_quat_opengl(camera_pos, camera_pos + look_direction)
    return camera_pos.astype(np.float32), camera_quat.astype(np.float32)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def make_cfg(
    scene: str,
    image_height: int,
    image_width: int,
    quick_load: bool,
    *,
    robot_model: str,
) -> dict[str, Any]:
    from omnigibson.utils.constants import STRUCTURE_CATEGORIES

    scene_cfg: dict[str, Any] = {
        "type": "InteractiveTraversableScene",
        "scene_model": scene,
        "trav_map_resolution": 0.1,
        "trav_map_with_objects": True,
    }
    if quick_load:
        scene_cfg["load_object_categories"] = list(STRUCTURE_CATEGORIES)

    return {
        "env": {
            "external_sensors": [
                {
                    "sensor_type": "VisionSensor",
                    "name": "dream_cam",
                    "modalities": ["rgb", "depth_linear"],
                    "sensor_kwargs": {
                        "image_height": image_height,
                        "image_width": image_width,
                    },
                    "position": [0.0, 0.0, 1.4],
                    "orientation": [0.0, 0.0, 0.0, 1.0],
                    "pose_frame": "world",
                    "include_in_obs": False,
                }
            ]
        },
        "render": {
            "viewer_width": image_width,
            "viewer_height": image_height,
        },
        "scene": scene_cfg,
        "robots": [
            {
                "model": robot_model.lower(),
                "obs_modalities": [],
                "action_type": "continuous",
                "action_normalize": True,
                "self_collision": False,
                "position": [0.0, 0.0, 100.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "pose_frame": "world",
            }
        ],
    }


def xyt_from_pose(pose: np.ndarray) -> np.ndarray:
    yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
    return np.array([float(pose[0, 3]), float(pose[1, 3]), yaw], dtype=np.float32)


def pose_from_xyt(xyt: np.ndarray, z: float) -> np.ndarray:
    base_pos = np.array([float(xyt[0]), float(xyt[1]), float(z)], dtype=np.float32)
    return matrix_from_pose(base_pos, yaw_quat_base(float(xyt[2]))).astype(np.float32)


def xyt_base_to_global(out_xyt: np.ndarray, current_pose: np.ndarray) -> np.ndarray:
    out_xyt = np.asarray(out_xyt, dtype=np.float32)
    current_pose = np.asarray(current_pose, dtype=np.float32)
    c = math.cos(float(current_pose[2]))
    s = math.sin(float(current_pose[2]))
    dx = c * float(out_xyt[0]) - s * float(out_xyt[1])
    dy = s * float(out_xyt[0]) + c * float(out_xyt[1])
    return np.array(
        [
            float(current_pose[0]) + dx,
            float(current_pose[1]) + dy,
            float(current_pose[2]) + float(out_xyt[2]),
        ],
        dtype=np.float32,
    )


def scale_camera_matrix(camera_k: np.ndarray, scale_factor: float) -> np.ndarray:
    scaled = np.asarray(camera_k, dtype=np.float32).copy()
    scaled[0, 0] *= scale_factor
    scaled[1, 1] *= scale_factor
    scaled[0, 2] *= scale_factor
    scaled[1, 2] *= scale_factor
    return scaled


def encode_rgb_for_robot_client(rgb: np.ndarray) -> np.ndarray:
    """RobotZmqClient.from_array decodes BGR and converts to RGB."""
    return encode_jpg(rgb[:, :, ::-1])


def encode_jpg(image: np.ndarray, quality: int = 90) -> np.ndarray:
    ok, compressed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode simulated RGB image.")
    return compressed


def encode_jp2(image: np.ndarray, quality: int = 800) -> np.ndarray:
    ok, compressed = cv2.imencode(
        ".jp2",
        image,
        [cv2.IMWRITE_JPEG2000_COMPRESSION_X1000, quality],
    )
    if not ok:
        raise RuntimeError("Failed to JPEG2000-encode simulated depth image.")
    return compressed


class MinimalDreamZmqServer:
    """Small self-contained subset of dream.core.server.BaseZmqServer.

    The simulator runs in the Isaac/OmniGibson environment, which may not have
    DREAM service-side dependencies such as sophuspy installed. Keeping this
    local avoids coupling the hardware-side adapter to the service env.
    """

    skip_duplicate_steps = True

    def __init__(
        self,
        send_port: int = 4401,
        recv_port: int = 4402,
        send_state_port: int = 4403,
        send_servo_port: int = 4404,
        use_remote_computer: bool = True,
        verbose: bool = False,
        image_scaling: float = 0.5,
        depth_scaling: float = 0.001,
    ):
        self.verbose = verbose
        self.image_scaling = image_scaling
        self.depth_scaling = depth_scaling
        try:
            import zmq as zmq_module
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "The simulator hardware ZMQ server requires pyzmq in the "
                "OmniGibson / IsaacSim environment. Install it with: "
                "conda run -n isaacsim51 python -m pip install pyzmq"
            ) from exc
        self.zmq = zmq_module
        self.context = self.zmq.Context()
        self.send_socket = self._make_pub_socket(send_port, use_remote_computer)
        self.send_state_socket = self._make_pub_socket(send_state_port, use_remote_computer)
        self.send_servo_socket = self._make_pub_socket(send_servo_port, use_remote_computer)
        self.recv_socket, self.recv_address = self._make_sub_socket(recv_port, use_remote_computer)
        self._last_step = -1
        self._state_step = 0
        self._done = False
        self.control_mode = "none"
        self._sent_obs_count = 0
        self._sent_state_count = 0
        self._sent_servo_count = 0
        self._last_status_time = time.time()
        print("[sim-zmq] ZMQ sockets are bound.")

    @property
    def done(self) -> bool:
        return self._done

    def _address(self, port: int, use_remote_computer: bool) -> str:
        if use_remote_computer:
            return f"tcp://*:{port}"
        return f"tcp://127.0.0.1:{port}"

    def _new_pub_socket(self):
        socket = self.context.socket(self.zmq.PUB)
        socket.setsockopt(self.zmq.SNDHWM, 1)
        socket.setsockopt(self.zmq.RCVHWM, 1)
        return socket

    def _new_sub_socket(self):
        socket = self.context.socket(self.zmq.SUB)
        socket.setsockopt(self.zmq.SUBSCRIBE, b"")
        socket.setsockopt(self.zmq.SNDHWM, 1)
        socket.setsockopt(self.zmq.RCVHWM, 1)
        socket.setsockopt(self.zmq.CONFLATE, 1)
        return socket

    def _make_pub_socket(self, port: int, use_remote_computer: bool):
        socket = self._new_pub_socket()
        address = self._address(port, use_remote_computer)
        print(f"[sim-zmq] Publishing on {address}")
        socket.bind(address)
        return socket

    def _make_sub_socket(self, port: int, use_remote_computer: bool):
        socket = self._new_sub_socket()
        address = self._address(port, use_remote_computer)
        print(f"[sim-zmq] Listening on {address}")
        socket.bind(address)
        return socket, address

    def _rescale_color_and_depth(self, color_image, depth_image, scaling: float):
        color_image = cv2.resize(
            color_image,
            (0, 0),
            fx=scaling,
            fy=scaling,
            interpolation=cv2.INTER_AREA,
        )
        depth_image = cv2.resize(
            depth_image,
            (0, 0),
            fx=scaling,
            fy=scaling,
            interpolation=cv2.INTER_NEAREST,
        )
        return color_image, depth_image

    def start(self):
        self._done = False
        self._send_thread = threading.Thread(
            target=self._thread_main,
            args=("obs", self.spin_send),
            daemon=True,
        )
        self._recv_thread = threading.Thread(
            target=self._thread_main,
            args=("action", self.spin_recv),
            daemon=True,
        )
        self._send_state_thread = threading.Thread(
            target=self._thread_main,
            args=("state", self.spin_send_state),
            daemon=True,
        )
        self._send_servo_thread = threading.Thread(
            target=self._thread_main,
            args=("servo", self.spin_send_servo),
            daemon=True,
        )
        self._send_thread.start()
        self._recv_thread.start()
        self._send_state_thread.start()
        self._send_servo_thread.start()
        print("[sim-zmq] sender/receiver threads started.", flush=True)

    def _thread_main(self, name: str, target) -> None:
        try:
            print(f"[sim-zmq] {name} thread running.", flush=True)
            target()
        except Exception:
            print(f"[sim-zmq] ERROR: {name} thread crashed.", flush=True)
            traceback.print_exc()
            self._done = True

    def spin_send(self):
        period = 1.0 / max(float(getattr(self.args, "observation_hz", 5.0)), 0.1)
        while self.is_running():
            data = self.get_full_observation_message()
            if data is not None:
                self.send_socket.send_pyobj(data)
                self._sent_obs_count += 1
                self._maybe_print_status()
            else:
                time.sleep(0.01)
                continue
            time.sleep(period)

    def spin_recv(self):
        while self.is_running():
            try:
                action = self.recv_socket.recv_pyobj(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                action = None
            if action is not None:
                action_step = int(action.get("step", -1))
                if self.skip_duplicate_steps and action_step <= self._last_step:
                    time.sleep(0.001)
                    continue
                self.handle_action(action)
                self._last_step = max(action_step, self._last_step)
                print(f"[sim-zmq] action #{self._last_step} handled: {list(action.keys())}")
            time.sleep(0.001)

    def spin_send_state(self):
        period = 1.0 / max(float(getattr(self.args, "state_hz", 20.0)), 1.0)
        while self.is_running():
            message = self.get_state_message()
            if message is not None:
                self._state_step += 1
                message["state_step"] = self._state_step
                self.send_state_socket.send_pyobj(message)
                self._sent_state_count += 1
                self._maybe_print_status()
            time.sleep(period)

    def spin_send_servo(self):
        period = 1.0 / max(float(getattr(self.args, "servo_hz", 5.0)), 0.5)
        while self.is_running():
            message = self.get_servo_message()
            if message is not None:
                self.send_servo_socket.send_pyobj(message)
                self._sent_servo_count += 1
                self._maybe_print_status()
            time.sleep(period)

    def _maybe_print_status(self) -> None:
        if not getattr(self.args, "verbose", False):
            return
        now = time.time()
        interval = max(float(getattr(self.args, "status_every", 5.0)), 0.5)
        if now - self._last_status_time < interval:
            return
        self._last_status_time = now
        print(
            "[sim-zmq] status "
            f"obs={self._sent_obs_count} "
            f"state={self._sent_state_count} "
            f"servo={self._sent_servo_count} "
            f"last_step={self._last_step} "
            f"at_goal={self._at_goal} "
            f"mode={self.control_mode}",
            flush=True,
        )

    def close_sockets(self):
        for socket_name in [
            "recv_socket",
            "send_socket",
            "send_state_socket",
            "send_servo_socket",
        ]:
            socket = getattr(self, socket_name, None)
            if socket is not None:
                socket.close(linger=0)
        self.context.term()


class SimulatedOmniGibsonZmqServer(MinimalDreamZmqServer):
    """Minimal virtual hardware server for DREAM RobotZmqClient."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        super().__init__(
            send_port=args.send_port,
            recv_port=args.recv_port,
            send_state_port=args.send_state_port,
            send_servo_port=args.send_servo_port,
            use_remote_computer=not args.local_only,
            verbose=args.verbose,
            image_scaling=args.servo_image_scaling,
            depth_scaling=0.001,
        )

        self._sim_lock = Lock()
        self._cached_lock = Lock()
        self._last_capture_time = 0.0
        self._obs_id = -1
        self._pose_graph: dict[int, np.ndarray] = {}
        self._latest_full_message: dict[str, Any] | None = None
        self._latest_servo_message: dict[str, Any] | None = None
        self._latest_rgb: np.ndarray | None = None
        self._latest_depth_m: np.ndarray | None = None
        self._latest_k: np.ndarray | None = None
        self._base_pose = np.eye(4, dtype=np.float32)
        self._camera_pose = np.eye(4, dtype=np.float32)
        self._camera_in_base = np.eye(4, dtype=np.float32)
        self._ee_in_base = np.eye(4, dtype=np.float32)
        self._joint_states = np.zeros(len(ROBOT_JOINTS), dtype=np.float32)
        self._joint_states[ARM_INDEX] = np.asarray(LOOK_FRONT, dtype=np.float32)
        self._joint_positions = np.zeros(len(ROBOT_JOINTS), dtype=np.float32)
        self._joint_velocities = np.zeros(len(ROBOT_JOINTS), dtype=np.float32)
        self._joint_forces = np.zeros(len(ROBOT_JOINTS), dtype=np.float32)
        self._at_goal = True
        self.control_mode = "navigation"
        self._base_z = 0.0

        self._init_simulator()
        self._write_config()

    def _init_simulator(self) -> None:
        import omnigibson as og
        from omnigibson.macros import gm

        self.og = og
        if self.args.headless:
            gm.HEADLESS = True
        gm.USE_GPU_DYNAMICS = False
        gm.ENABLE_OBJECT_STATES = False
        gm.ENABLE_TRANSITION_RULES = False

        cfg = make_cfg(
            scene=self.args.scene,
            image_height=self.args.image_height,
            image_width=self.args.image_width,
            quick_load=self.args.quick_load,
            robot_model=self.args.robot_model,
        )
        self.env = og.Environment(configs=cfg)
        self.sensor = self.env.external_sensors["dream_cam"]
        self.robot = self.env.robots[0]

        start_xyt, start_z = self._choose_start_xyt()
        self._base_z = start_z
        self._set_base_xyt(start_xyt, render=False)

        zero_action = {self.robot.name: th.zeros(self.robot.action_dim, dtype=th.float32)}
        for _ in range(max(0, int(self.args.settle_steps))):
            try:
                self.env.step(zero_action)
            except Exception:
                og.sim.render()
        self._set_base_xyt(start_xyt, render=True)
        self._capture_observation(force=True)

    def _choose_start_xyt(self) -> tuple[np.ndarray, float]:
        if self.args.start_x is not None and self.args.start_y is not None:
            z = float(self.args.start_z) if self.args.start_z is not None else 0.0
            yaw = float(self.args.start_yaw)
            return np.array([self.args.start_x, self.args.start_y, yaw], dtype=np.float32), z

        floor, point = self.env.scene.get_random_point(floor=0, robot=self.robot)
        point_np = as_numpy(point).astype(np.float32)
        yaw = float(self.args.start_yaw)
        print(f"[sim-zmq] sampled start floor={floor} point={point_np.tolist()} yaw={yaw:.3f}")
        return np.array([point_np[0], point_np[1], yaw], dtype=np.float32), float(point_np[2])

    def _write_config(self) -> None:
        if self.output_dir is None:
            return
        payload = {
            "scene": self.args.scene,
            "robot_model": self.args.robot_model,
            "image_width": self.args.image_width,
            "image_height": self.args.image_height,
            "headless": self.args.headless,
            "quick_load": self.args.quick_load,
            "ports": {
                "observations": self.args.send_port,
                "actions": self.args.recv_port,
                "state": self.args.send_state_port,
                "servo": self.args.send_servo_port,
            },
            "pose_convention": {
                "map_frame": "OmniGibson world",
                "tracking_frame": "robot base",
                "camera_pose": "OpenCV camera-to-world T_wc",
            },
            "notes": "Manipulation commands are accepted as no-ops in this first-stage adapter.",
        }
        (self.output_dir / "simulated_zmq_server_config.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _camera_pose_from_base_xyt(self, xyt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base_position = np.array([float(xyt[0]), float(xyt[1]), self._base_z], dtype=np.float32)
        camera_position, camera_orientation = robot_camera_pose_from_base(
            base_position,
            float(xyt[2]),
            camera_height=self.args.camera_height,
            camera_forward_offset=self.args.robot_camera_forward_offset,
            camera_lateral_offset=self.args.robot_camera_lateral_offset,
            look_ahead=self.args.robot_camera_look_ahead,
            pitch_deg=self.args.pitch_deg,
        )
        camera_pose = camera_pose_opengl_to_opencv(camera_position, camera_orientation)
        return camera_position, camera_orientation, camera_pose

    def _set_base_xyt(self, xyt: np.ndarray, render: bool = True) -> None:
        xyt = np.asarray(xyt, dtype=np.float32)
        base_position = np.array([float(xyt[0]), float(xyt[1]), self._base_z], dtype=np.float32)
        base_orientation = yaw_quat_base(float(xyt[2]))
        camera_position, camera_orientation, camera_pose = self._camera_pose_from_base_xyt(xyt)
        base_pose = pose_from_xyt(xyt, self._base_z)
        camera_in_base = np.linalg.inv(base_pose) @ camera_pose

        with self._sim_lock:
            self.robot.set_position_orientation(
                position=th.tensor(base_position, dtype=th.float32),
                orientation=th.tensor(base_orientation, dtype=th.float32),
                frame="world",
            )
            self.sensor.set_position_orientation(
                position=th.tensor(camera_position, dtype=th.float32),
                orientation=th.tensor(camera_orientation, dtype=th.float32),
                frame="world",
            )
            if render:
                for _ in range(max(1, int(self.args.render_steps))):
                    self.og.sim.render()

        with self._cached_lock:
            self._base_pose = base_pose.astype(np.float32)
            self._camera_pose = camera_pose.astype(np.float32)
            self._camera_in_base = camera_in_base.astype(np.float32)
            self._joint_positions[BASE_INDEX] = xyt

    def _update_cached_base_xyt(self, xyt: np.ndarray) -> None:
        xyt = np.asarray(xyt, dtype=np.float32)
        base_pose = pose_from_xyt(xyt, self._base_z)
        _, _, camera_pose = self._camera_pose_from_base_xyt(xyt)
        camera_in_base = np.linalg.inv(base_pose) @ camera_pose

        with self._cached_lock:
            self._base_pose = base_pose.astype(np.float32)
            self._camera_pose = camera_pose.astype(np.float32)
            self._camera_in_base = camera_in_base.astype(np.float32)
            self._joint_positions[BASE_INDEX] = xyt

    def _capture_observation(self, force: bool = False) -> dict[str, Any] | None:
        now = time.time()
        period = 1.0 / max(float(self.args.observation_hz), 0.1)
        if not force and self._latest_full_message is not None and now - self._last_capture_time < period:
            return None

        with self._sim_lock:
            for _ in range(max(1, int(self.args.render_steps))):
                self.og.sim.render()
            obs, _ = self.sensor.get_obs()

        rgb = as_numpy(obs["rgb"])
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        depth = as_numpy(obs["depth_linear"]).squeeze().astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth[(depth < 0.0) | (depth > self.args.max_depth)] = 0.0
        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        camera_k = as_numpy(self.sensor.intrinsic_matrix).astype(np.float32)

        with self._cached_lock:
            self._obs_id += 1
            obs_id = self._obs_id
            base_pose = self._base_pose.copy()
            camera_pose = self._camera_pose.copy()
            camera_in_base = self._camera_in_base.copy()
            self._pose_graph[obs_id] = base_pose.copy()
            pose_graph = {idx: pose for idx, pose in self._pose_graph.items() if idx != obs_id}
            xyt = xyt_from_pose(base_pose)
            self._latest_rgb = rgb
            self._latest_depth_m = depth
            self._latest_k = camera_k
            self._last_capture_time = time.time()

        full_message = {
            "timestamp": self._last_capture_time,
            "pose_graph": pose_graph,
            "just_pose_graph": False,
            "compass": np.array([xyt[2]], dtype=np.float32),
            "gps": xyt[:2].astype(np.float32),
            "obs_id": obs_id,
            "rgb": encode_rgb_for_robot_client(rgb),
            "depth": encode_jp2(depth_mm),
            "camera_K": camera_k,
            "tracking_in_map_pose": base_pose,
            "camera_in_tracking_pose": camera_in_base,
            "base_in_tracking_pose": np.eye(4, dtype=np.float32),
            "recv_address": self.recv_address,
            "step": self._last_step,
            "at_goal": self._at_goal,
            "is_simulation": True,
        }

        servo_rgb, servo_depth = self._rescale_color_and_depth(rgb, depth, self.image_scaling)
        servo_depth_mm = np.clip(servo_depth * 1000.0, 0, 65535).astype(np.uint16)
        servo_message = {
            "timestamp": full_message["timestamp"],
            "rgb": encode_jpg(servo_rgb[:, :, ::-1]),
            "depth": encode_jp2(servo_depth_mm),
            "camera_in_arm_base_pose": camera_in_base,
            "camera_K": scale_camera_matrix(camera_k, self.image_scaling),
            "depth_K": scale_camera_matrix(camera_k, self.image_scaling),
            "image_scaling": self.image_scaling,
            "depth_scaling": self.depth_scaling,
            "color_shape": servo_rgb.shape,
            "depth_shape": servo_depth_mm.shape,
            "step": self._last_step,
            "is_simulation": True,
        }

        with self._cached_lock:
            self._latest_full_message = full_message
            self._latest_servo_message = servo_message
        return full_message

    def _execute_base_motion(self, goal_xyt: np.ndarray) -> None:
        start_xyt = self.get_base_xyt()
        goal_xyt = np.asarray(goal_xyt, dtype=np.float32)
        distance = float(np.linalg.norm(goal_xyt[:2] - start_xyt[:2]))
        yaw_delta = wrap_angle(float(goal_xyt[2] - start_xyt[2]))
        steps_by_dist = int(math.ceil(distance / max(self.args.motion_step_m, 1e-3)))
        steps_by_yaw = int(math.ceil(abs(yaw_delta) / max(self.args.motion_step_rad, 1e-3)))
        steps = max(1, steps_by_dist, steps_by_yaw)
        steps = min(steps, max(1, int(self.args.max_motion_steps)))

        self._at_goal = False
        for idx in range(1, steps + 1):
            if self.done:
                break
            alpha = float(idx) / float(steps)
            xyt = np.array(
                [
                    (1.0 - alpha) * start_xyt[0] + alpha * goal_xyt[0],
                    (1.0 - alpha) * start_xyt[1] + alpha * goal_xyt[1],
                    start_xyt[2] + alpha * yaw_delta,
                ],
                dtype=np.float32,
            )
            if self.args.apply_motion_to_sim:
                self._set_base_xyt(xyt, render=self.args.render_during_motion)
            else:
                self._update_cached_base_xyt(xyt)
            if self.args.motion_step_delay > 0:
                time.sleep(self.args.motion_step_delay)
        if self.args.apply_motion_to_sim:
            self._set_base_xyt(goal_xyt, render=self.args.render_during_motion)
        else:
            self._update_cached_base_xyt(goal_xyt)
        self._at_goal = True

    def get_base_xyt(self) -> np.ndarray:
        with self._cached_lock:
            return xyt_from_pose(self._base_pose)

    def get_control_mode(self) -> str:
        return self.control_mode

    def get_full_observation_message(self) -> dict[str, Any] | None:
        with self._cached_lock:
            if self._latest_full_message is None:
                return None
            return dict(self._latest_full_message)

    def tick(self) -> None:
        """Update simulator-owned RGB-D cache from the main thread."""
        if not self.args.continuous_capture:
            return
        self._capture_observation(force=False)

    def get_state_message(self) -> dict[str, Any] | None:
        with self._cached_lock:
            base_pose = self._base_pose.copy()
            camera_pose = self._camera_pose.copy()
            camera_in_base = self._camera_in_base.copy()
            ee_in_base = self._ee_in_base.copy()
            xyt = xyt_from_pose(base_pose)
            joint_states = self._joint_states.copy()
            joint_velocities = self._joint_velocities.copy()
            joint_forces = self._joint_forces.copy()
            joint_positions = self._joint_positions.copy()
            joint_positions[BASE_INDEX] = xyt

        return {
            "gps": xyt[:2].astype(np.float32),
            "compass": np.array([xyt[2]], dtype=np.float32),
            "base_in_map_pose": base_pose,
            "arm_base_in_map_pose": base_pose,
            "camera_in_arm_base_pose": camera_in_base,
            "camera_in_base_pose": camera_in_base,
            "camera_in_map_pose": camera_pose,
            "ee_in_arm_base_pose": ee_in_base,
            "ee_in_base_pose": ee_in_base,
            "ee_in_map_pose": base_pose @ ee_in_base,
            "joint_states": joint_states,
            "joint_velocities": joint_velocities,
            "joint_forces": joint_forces,
            "joint_positions": joint_positions,
            "at_goal": bool(self._at_goal),
            "is_homed": True,
            "is_runstopped": False,
            "control_mode": self.get_control_mode(),
            "step": self._last_step,
            "is_simulation": True,
        }

    def get_servo_message(self) -> dict[str, Any] | None:
        with self._cached_lock:
            if self._latest_servo_message is None:
                return None
            return dict(self._latest_servo_message)

    def handle_action(self, action: dict[str, Any]) -> None:
        if self.args.verbose:
            print("[sim-zmq] action:", action)

        if "posture" in action:
            posture = action["posture"]
            if posture == "navigation":
                self.control_mode = "navigation"
            elif posture == "manipulation":
                self.control_mode = "manipulation"
            else:
                print(f"[sim-zmq] unsupported posture: {posture}")

        if "control_mode" in action:
            mode = action["control_mode"]
            if mode in {"navigation", "manipulation", "none"}:
                self.control_mode = mode
            else:
                print(f"[sim-zmq] unsupported control_mode: {mode}")

        elif "xyt" in action:
            goal_xyt = np.asarray(action["xyt"], dtype=np.float32).reshape(3)
            if bool(action.get("nav_relative", False)):
                goal_xyt = xyt_base_to_global(goal_xyt, self.get_base_xyt()).astype(np.float32)
            self.control_mode = "navigation"
            self._execute_base_motion(goal_xyt)

        elif "base_velocity" in action:
            velocity = action["base_velocity"]
            v = float(velocity.get("v", 0.0))
            w = float(velocity.get("w", 0.0))
            current = self.get_base_xyt()
            dt = float(self.args.velocity_command_dt)
            goal = np.array(
                [
                    current[0] + v * math.cos(float(current[2])) * dt,
                    current[1] + v * math.sin(float(current[2])) * dt,
                    current[2] + w * dt,
                ],
                dtype=np.float32,
            )
            self._execute_base_motion(goal)

        elif "servo_angle" in action:
            with self._cached_lock:
                angle = np.asarray(action["servo_angle"], dtype=np.float32).reshape(-1)
                count = min(len(angle), len(ARM_INDEX))
                self._joint_states[ARM_INDEX[:count]] = angle[:count]
                self._joint_positions[ARM_INDEX[:count]] = angle[:count]

        elif "gripper" in action:
            with self._cached_lock:
                self._joint_states[GRIPPER_INDEX] = float(action["gripper"])
                self._joint_positions[GRIPPER_INDEX] = float(action["gripper"])

        elif "save_map" in action or "load_map" in action:
            print("[sim-zmq] map save/load requested; no-op in simulator hardware server.")

        elif action.get("slam_pause") or action.get("slam_resume"):
            print("[sim-zmq] SLAM pause/resume requested; no-op because simulator poses are ground truth.")

        else:
            print("[sim-zmq] unsupported action keys:", list(action.keys()))

    def is_running(self) -> bool:
        return not self.done

    def shutdown(self) -> None:
        self._done = True
        time.sleep(0.2)
        try:
            self.og.shutdown()
        except Exception as exc:
            print("[sim-zmq] warning: failed to shutdown OmniGibson cleanly:", repr(exc))
        try:
            self.close_sockets()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="hotel_suite_large")
    parser.add_argument("--robot-model", default="fetch")
    parser.add_argument("--image-height", type=int, default=240)
    parser.add_argument("--image-width", type=int, default=424)
    parser.add_argument("--camera-height", type=float, default=1.25)
    parser.add_argument("--robot-camera-forward-offset", type=float, default=0.35)
    parser.add_argument("--robot-camera-lateral-offset", type=float, default=0.0)
    parser.add_argument("--robot-camera-look-ahead", type=float, default=2.0)
    parser.add_argument("--pitch-deg", type=float, default=-8.0)
    parser.add_argument("--max-depth", type=float, default=3.5)
    parser.add_argument("--start-x", type=float, default=None)
    parser.add_argument("--start-y", type=float, default=None)
    parser.add_argument("--start-z", type=float, default=None)
    parser.add_argument("--start-yaw", type=float, default=0.0)
    parser.add_argument("--settle-steps", type=int, default=30)
    parser.add_argument("--render-steps", type=int, default=2)
    parser.add_argument("--observation-hz", type=float, default=5.0)
    parser.add_argument("--state-hz", type=float, default=20.0)
    parser.add_argument("--servo-hz", type=float, default=5.0)
    parser.add_argument("--status-every", type=float, default=5.0)
    parser.add_argument("--servo-image-scaling", type=float, default=0.5)
    parser.add_argument("--motion-step-m", type=float, default=0.08)
    parser.add_argument("--motion-step-rad", type=float, default=0.12)
    parser.add_argument("--motion-step-delay", type=float, default=0.02)
    parser.add_argument("--max-motion-steps", type=int, default=160)
    parser.add_argument("--velocity-command-dt", type=float, default=0.25)
    parser.add_argument("--continuous-capture", action="store_true", help="Continuously refresh the RGB-D observation cache from the main thread.")
    parser.add_argument("--apply-motion-to-sim", action="store_true", help="Apply base motion commands to the OmniGibson robot prim instead of only updating the DREAM pose cache.")
    parser.add_argument("--render-during-motion", action="store_true", help="Render the simulator at every interpolated base motion step.")
    parser.add_argument("--send-port", type=int, default=4401)
    parser.add_argument("--recv-port", type=int, default=4402)
    parser.add_argument("--send-state-port", type=int, default=4403)
    parser.add_argument("--send-servo-port", type=int, default=4404)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--local-only", action="store_true", help="Bind sockets to 127.0.0.1 instead of all interfaces.")
    parser.add_argument("--quick-load", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    args.robot_model = args.robot_model.strip().lower()
    if args.robot_model not in SUPPORTED_ROBOT_MODELS:
        supported = ", ".join(sorted(SUPPORTED_ROBOT_MODELS))
        raise ValueError(f"Unsupported robot model '{args.robot_model}'. Supported: {supported}")
    return args


def main() -> None:
    args = parse_args()
    server = SimulatedOmniGibsonZmqServer(args)

    def _request_shutdown(signum, _frame):
        print(f"[sim-zmq] received signal {signum}; shutting down.")
        server.shutdown()

    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)

    print("[sim-zmq] server ready.")
    print("[sim-zmq] observation port:", args.send_port)
    print("[sim-zmq] action port:", args.recv_port)
    print("[sim-zmq] state port:", args.send_state_port)
    print("[sim-zmq] servo port:", args.send_servo_port)
    server.start()
    try:
        while server.is_running():
            server.tick()
            time.sleep(0.01)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
