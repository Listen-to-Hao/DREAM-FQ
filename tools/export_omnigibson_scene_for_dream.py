#!/usr/bin/env python3
"""Export OmniGibson RGB-D observations into DREAM service-side format.

The output layout matches tools/run_office_service_side_mapping.py:

    output_dir/
      frames.json
      summary.json
      cameras.json
      rgb/000000.png
      depth_pro_results/000000_depth.png
      intrinsics/000000.npy
      camera_pose/000000.npy
      world_to_camera/000000.npy

This is a simulation adapter for early DREAM perception testing. It can either
sample free camera viewpoints on the scene traversability map, or load an
OmniGibson robot and drive the RGB-D camera from a robot trajectory. It captures
RGB and linear depth from an OmniGibson VisionSensor, converts the camera pose
to an OpenCV camera convention, and writes a DREAM-compatible offline dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from PIL import Image
from scipy.spatial.transform import Rotation

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.utils.constants import STRUCTURE_CATEGORIES


DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "behavior_hotel_suite_large_capture"
)

SUPPORTED_ROBOT_MODELS = {"fetch", "freight", "husky", "locobot", "turtlebot"}


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def look_at_quat_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return xyzw quaternion for an Omniverse/OpenGL-style camera.

    Omni cameras look along local -Z with local +Y as image up. DREAM's mapping
    later consumes an OpenCV-style camera pose; that conversion is handled by
    camera_pose_opengl_to_opencv().
    """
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


def yaw_quat_opengl(position: np.ndarray, yaw: float, pitch_deg: float) -> np.ndarray:
    direction = np.array([math.cos(yaw), math.sin(yaw), math.tan(math.radians(pitch_deg))])
    target = np.asarray(position, dtype=np.float64) + direction
    return look_at_quat_opengl(position, target)


def camera_pose_opengl_to_opencv(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    """Convert Omni/OpenGL camera pose to DREAM/OpenCV camera-to-world pose."""
    t_world_gl = np.eye(4, dtype=np.float64)
    t_world_gl[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix()
    t_world_gl[:3, 3] = np.asarray(position, dtype=np.float64)

    # OpenGL camera frame: x right, y up, -z forward.
    # OpenCV/DREAM frame: x right, y down, +z forward.
    gl_from_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    return (t_world_gl @ gl_from_cv).astype(np.float32)


def make_cfg(
    scene: str,
    image_height: int,
    image_width: int,
    quick_load: bool,
    *,
    trajectory_mode: str,
    robot_model: str,
) -> dict[str, Any]:
    scene_cfg: dict[str, Any] = {
        "type": "InteractiveTraversableScene",
        "scene_model": scene,
        "trav_map_resolution": 0.1,
        "trav_map_with_objects": True,
    }
    if quick_load:
        scene_cfg["load_object_categories"] = list(STRUCTURE_CATEGORIES)

    cfg: dict[str, Any] = {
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
    }

    if trajectory_mode in {"robot_path", "robot_explore"}:
        cfg["robots"] = [
            {
                "model": robot_model.lower(),
                "obs_modalities": [],
                "action_type": "continuous",
                "action_normalize": True,
                "self_collision": False,
                # Keep the robot away from dense scene geometry during initial
                # asset loading. It is moved to the first sampled trajectory
                # pose before settling and capture.
                "position": [0.0, 0.0, 100.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "pose_frame": "world",
            }
        ]

    return cfg


def sample_viewpoints(
    scene: Any,
    num_frames: int,
    camera_height: float,
    seed: int,
    look_mode: str,
    pitch_deg: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    raw_positions = []
    for _ in range(num_frames):
        _, point = scene.get_random_point(floor=0)
        point_np = as_numpy(point).astype(np.float64)
        point_np[2] += camera_height
        raw_positions.append(point_np)

    if raw_positions:
        center = np.mean(np.stack(raw_positions, axis=0), axis=0)
    else:
        center = np.array([0.0, 0.0, camera_height], dtype=np.float64)
    center[2] = camera_height

    viewpoints = []
    for idx, pos in enumerate(raw_positions):
        if look_mode == "center":
            target = center.copy()
            target[2] = pos[2] + math.tan(math.radians(pitch_deg)) * np.linalg.norm(target[:2] - pos[:2])
            quat = look_at_quat_opengl(pos, target)
        elif look_mode == "random":
            quat = yaw_quat_opengl(pos, float(rng.uniform(-math.pi, math.pi)), pitch_deg)
        else:
            if idx % 2 == 0:
                target = center.copy()
                target[2] = pos[2] + math.tan(math.radians(pitch_deg)) * np.linalg.norm(target[:2] - pos[:2])
                quat = look_at_quat_opengl(pos, target)
            else:
                quat = yaw_quat_opengl(pos, float(rng.uniform(-math.pi, math.pi)), pitch_deg)
        viewpoints.append((pos.astype(np.float32), quat.astype(np.float32)))
    return viewpoints


def matrix_from_pose(position: np.ndarray, orientation_xyzw: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Rotation.from_quat(orientation_xyzw).as_matrix().astype(np.float32)
    pose[:3, 3] = np.asarray(position, dtype=np.float32)
    return pose


def yaw_quat_base(yaw: float) -> np.ndarray:
    return Rotation.from_euler("z", yaw).as_quat().astype(np.float32)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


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


def resample_xy_path(path_xy: np.ndarray, num_frames: int) -> np.ndarray:
    if path_xy.shape[0] == 0:
        raise ValueError("Cannot resample an empty path.")
    if path_xy.shape[0] == 1 or num_frames <= 1:
        return np.repeat(path_xy[:1], max(num_frames, 1), axis=0)

    segment_lengths = np.linalg.norm(path_xy[1:] - path_xy[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-6:
        return np.repeat(path_xy[:1], num_frames, axis=0)

    samples = np.linspace(0.0, total, num_frames)
    resampled = []
    for sample in samples:
        idx = int(np.searchsorted(cumulative, sample, side="right") - 1)
        idx = min(max(idx, 0), len(segment_lengths) - 1)
        denom = max(float(segment_lengths[idx]), 1e-8)
        alpha = float(sample - cumulative[idx]) / denom
        point = (1.0 - alpha) * path_xy[idx] + alpha * path_xy[idx + 1]
        resampled.append(point)
    return np.stack(resampled, axis=0).astype(np.float32)


def sample_robot_path_viewpoints(
    scene: Any,
    robot: Any,
    num_frames: int,
    seed: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    min_path_distance: float,
    max_attempts: int,
) -> list[dict[str, Any]]:
    np.random.seed(seed)
    th.manual_seed(seed)

    best_path: np.ndarray | None = None
    best_distance = -1.0
    best_floor = 0
    best_start: np.ndarray | None = None
    best_goal: np.ndarray | None = None

    for _ in range(max_attempts):
        floor, start = scene.get_random_point(floor=0, robot=robot)
        _, goal = scene.get_random_point(floor=floor, reference_point=start, robot=robot)
        path, distance = scene.get_shortest_path(
            floor=floor,
            source_world=start[:2],
            target_world=goal[:2],
            entire_path=True,
            robot=robot,
        )
        if path is None or distance is None:
            continue
        distance_f = float(as_numpy(distance))
        path_np = as_numpy(path).astype(np.float32)
        if path_np.shape[0] >= 2 and distance_f > best_distance:
            best_path = path_np
            best_distance = distance_f
            best_floor = int(floor)
            best_start = as_numpy(start).astype(np.float32)
            best_goal = as_numpy(goal).astype(np.float32)
        if distance_f >= min_path_distance:
            break

    if best_path is None or best_start is None or best_goal is None:
        raise RuntimeError(
            "Failed to sample a traversable robot path. Try lowering "
            "--robot-min-path-distance or increasing --robot-path-attempts."
        )

    return robot_viewpoints_from_xy_path(
        path_xy=best_path,
        num_frames=num_frames,
        z=float(best_start[2]),
        floor=best_floor,
        camera_height=camera_height,
        camera_forward_offset=camera_forward_offset,
        camera_lateral_offset=camera_lateral_offset,
        look_ahead=look_ahead,
        pitch_deg=pitch_deg,
        path_distance=best_distance,
        path_start=best_start,
        path_goal=best_goal,
        trajectory_mode="robot_path",
    )


def robot_viewpoints_from_xy_path(
    path_xy: np.ndarray,
    num_frames: int,
    z: float,
    floor: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    path_distance: float,
    path_start: np.ndarray,
    path_goal: np.ndarray,
    trajectory_mode: str,
    exploration_goals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    xy_samples = resample_xy_path(path_xy.astype(np.float32), num_frames)
    viewpoints: list[dict[str, Any]] = []
    for idx, xy in enumerate(xy_samples):
        if idx < xy_samples.shape[0] - 1:
            direction = xy_samples[idx + 1] - xy
        elif idx > 0:
            direction = xy - xy_samples[idx - 1]
        else:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        yaw = float(math.atan2(float(direction[1]), float(direction[0])))

        base_pos = np.array([float(xy[0]), float(xy[1]), z], dtype=np.float32)
        base_quat = yaw_quat_base(yaw)
        camera_pos, camera_quat = robot_camera_pose_from_base(
            base_pos,
            yaw,
            camera_height=camera_height,
            camera_forward_offset=camera_forward_offset,
            camera_lateral_offset=camera_lateral_offset,
            look_ahead=look_ahead,
            pitch_deg=pitch_deg,
        )
        camera_pose_cv = camera_pose_opengl_to_opencv(camera_pos, camera_quat)
        base_pose = matrix_from_pose(base_pos, base_quat)
        camera_in_base = np.linalg.inv(base_pose) @ camera_pose_cv

        viewpoints.append(
            {
                "position": camera_pos.astype(np.float32),
                "orientation": camera_quat.astype(np.float32),
                "base_position": base_pos.astype(np.float32),
                "base_orientation": base_quat.astype(np.float32),
                "base_yaw": yaw,
                "base_pose": base_pose.astype(np.float32),
                "camera_in_base": camera_in_base.astype(np.float32),
                "path_index": idx,
                "floor": int(floor),
                "path_distance_m": float(path_distance),
                "path_start": path_start.astype(float).tolist(),
                "path_goal": path_goal.astype(float).tolist(),
                "trajectory_mode": trajectory_mode,
                "exploration_goals": exploration_goals or [],
            }
        )
    return viewpoints


def sample_robot_exploration_viewpoints(
    scene: Any,
    robot: Any,
    num_frames: int,
    seed: int,
    camera_height: float,
    camera_forward_offset: float,
    camera_lateral_offset: float,
    look_ahead: float,
    pitch_deg: float,
    min_goal_distance: float,
    goal_candidates: int,
    max_goals: int,
    fallback_min_path_distance: float,
    fallback_max_attempts: int,
) -> list[dict[str, Any]]:
    """Build a coverage-oriented multi-goal robot path on the traversability map.

    This is a simulation-side autonomous sampler. It does not call DREAM's
    online RobotAgent yet; instead it chooses reachable goals that are far from
    already visited positions, links them with OmniGibson shortest paths, and
    resamples the chained path to the requested frame count.
    """
    np.random.seed(seed)
    th.manual_seed(seed)

    floor, start = scene.get_random_point(floor=0, robot=robot)
    start_np = as_numpy(start).astype(np.float32)
    current = start_np.copy()
    visited_xy = [start_np[:2].copy()]
    chained_path = [start_np[:2].copy()]
    total_distance = 0.0
    goals_meta: list[dict[str, Any]] = []

    for goal_id in range(max(1, int(max_goals))):
        best: dict[str, Any] | None = None
        current_th = th.tensor(current, dtype=th.float32)
        for _ in range(max(1, int(goal_candidates))):
            try:
                _, candidate = scene.get_random_point(
                    floor=floor,
                    reference_point=current_th,
                    robot=robot,
                )
                candidate_np = as_numpy(candidate).astype(np.float32)
                direct_distance = float(np.linalg.norm(candidate_np[:2] - current[:2]))
                if direct_distance < min_goal_distance:
                    continue
                path, distance = scene.get_shortest_path(
                    floor=floor,
                    source_world=current[:2],
                    target_world=candidate_np[:2],
                    entire_path=True,
                    robot=robot,
                )
            except Exception:
                continue
            if path is None or distance is None:
                continue

            path_np = as_numpy(path).astype(np.float32)
            if path_np.shape[0] < 2:
                continue
            distance_f = float(as_numpy(distance))
            nearest_visited = min(
                float(np.linalg.norm(candidate_np[:2] - visited))
                for visited in visited_xy
            )
            # Prefer goals that expand coverage; path length is a mild tie-break.
            score = nearest_visited + 0.25 * distance_f
            if best is None or score > float(best["score"]):
                best = {
                    "score": score,
                    "candidate": candidate_np,
                    "path": path_np,
                    "distance": distance_f,
                    "nearest_visited_distance": nearest_visited,
                    "direct_distance": direct_distance,
                }

        if best is None:
            break

        segment = best["path"]
        chained_path.extend([point.astype(np.float32) for point in segment[1:]])
        current = best["candidate"].copy()
        visited_xy.append(current[:2].copy())
        total_distance += float(best["distance"])
        goals_meta.append(
            {
                "goal_id": goal_id,
                "goal_position": current.astype(float).tolist(),
                "segment_distance_m": float(best["distance"]),
                "direct_distance_m": float(best["direct_distance"]),
                "nearest_visited_distance_m": float(best["nearest_visited_distance"]),
                "score": float(best["score"]),
            }
        )

    if len(chained_path) < 2:
        print(
            "[warn] robot_explore failed to build a multi-goal path; "
            "falling back to robot_path sampling."
        )
        return sample_robot_path_viewpoints(
            scene=scene,
            robot=robot,
            num_frames=num_frames,
            seed=seed,
            camera_height=camera_height,
            camera_forward_offset=camera_forward_offset,
            camera_lateral_offset=camera_lateral_offset,
            look_ahead=look_ahead,
            pitch_deg=pitch_deg,
            min_path_distance=fallback_min_path_distance,
            max_attempts=fallback_max_attempts,
        )

    path_np = np.stack(chained_path, axis=0).astype(np.float32)
    return robot_viewpoints_from_xy_path(
        path_xy=path_np,
        num_frames=num_frames,
        z=float(start_np[2]),
        floor=int(floor),
        camera_height=camera_height,
        camera_forward_offset=camera_forward_offset,
        camera_lateral_offset=camera_lateral_offset,
        look_ahead=look_ahead,
        pitch_deg=pitch_deg,
        path_distance=total_distance,
        path_start=start_np,
        path_goal=current,
        trajectory_mode="robot_explore",
        exploration_goals=goals_meta,
    )


def set_robot_and_camera_pose(
    robot: Any,
    sensor: Any,
    *,
    base_position: np.ndarray,
    base_yaw: float,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    base_quat = yaw_quat_base(base_yaw)
    camera_position, camera_orientation = robot_camera_pose_from_base(
        base_position,
        base_yaw,
        camera_height=args.camera_height,
        camera_forward_offset=args.robot_camera_forward_offset,
        camera_lateral_offset=args.robot_camera_lateral_offset,
        look_ahead=args.robot_camera_look_ahead,
        pitch_deg=args.pitch_deg,
    )
    robot.set_position_orientation(
        position=th.tensor(base_position, dtype=th.float32),
        orientation=th.tensor(base_quat, dtype=th.float32),
        frame="world",
    )
    sensor.set_position_orientation(
        position=th.tensor(camera_position, dtype=th.float32),
        orientation=th.tensor(camera_orientation, dtype=th.float32),
        frame="world",
    )
    return camera_position, camera_orientation


def visualize_robot_motion_between_viewpoints(
    robot: Any,
    sensor: Any,
    previous_viewpoint: dict[str, Any],
    current_viewpoint: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    steps = max(1, int(args.motion_steps_per_frame))
    prev_pos = np.asarray(previous_viewpoint["base_position"], dtype=np.float32)
    curr_pos = np.asarray(current_viewpoint["base_position"], dtype=np.float32)
    prev_yaw = float(previous_viewpoint["base_yaw"])
    curr_yaw = float(current_viewpoint["base_yaw"])
    yaw_delta = wrap_angle(curr_yaw - prev_yaw)

    for step in range(1, steps + 1):
        alpha = float(step) / float(steps)
        base_pos = (1.0 - alpha) * prev_pos + alpha * curr_pos
        base_yaw = prev_yaw + alpha * yaw_delta
        set_robot_and_camera_pose(
            robot,
            sensor,
            base_position=base_pos.astype(np.float32),
            base_yaw=base_yaw,
            args=args,
        )
        og.sim.render()
        if args.motion_step_delay > 0:
            time.sleep(args.motion_step_delay)


def save_capture_map(scene: Any, viewpoints: list[Any], output_dir: Path) -> None:
    trav_map = as_numpy(scene.trav_map.floor_map[0])
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(trav_map, cmap="gray")
    ax.set_title("Sampled camera / robot viewpoints on traversability map")
    ax.axis("off")
    map_points = []
    for idx, viewpoint in enumerate(viewpoints):
        pos = viewpoint["base_position"] if isinstance(viewpoint, dict) else viewpoint[0]
        xy_map = as_numpy(scene.trav_map.world_to_map(th.tensor(pos[:2], dtype=th.float32)))
        row, col = int(xy_map[0]), int(xy_map[1])
        map_points.append([col, row])
        ax.scatter([col], [row], c="red", s=18)
        if idx % max(1, len(viewpoints) // 20) == 0 or idx == len(viewpoints) - 1:
            ax.text(col + 2, row + 2, str(idx), color="yellow", fontsize=7)
    if len(map_points) >= 2:
        points = np.asarray(map_points)
        ax.plot(points[:, 0], points[:, 1], c="cyan", linewidth=1.2, alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "sampled_viewpoints_on_trav_map.png", dpi=180)
    plt.close(fig)


def save_object_summary(env: Any, output_dir: Path) -> dict[str, Any]:
    categories: dict[str, int] = {}
    objects = []
    for obj in getattr(env.scene, "objects", []):
        category = getattr(obj, "category", "unknown")
        categories[category] = categories.get(category, 0) + 1
        try:
            pos, orn = obj.get_position_orientation()
            pos_list = as_numpy(pos).astype(float).tolist()
            orn_list = as_numpy(orn).astype(float).tolist()
        except Exception:
            pos_list = None
            orn_list = None
        objects.append(
            {
                "name": getattr(obj, "name", None),
                "category": category,
                "position": pos_list,
                "orientation_xyzw": orn_list,
            }
        )

    payload = {
        "num_objects": len(objects),
        "categories": dict(sorted(categories.items(), key=lambda item: item[0])),
        "top_categories": sorted(categories.items(), key=lambda item: item[1], reverse=True)[:50],
        "objects": objects,
    }
    (output_dir / "omnigibson_objects.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def export_dataset(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).expanduser().resolve()
    stop_signal_path = Path(args.stop_signal_path).expanduser().resolve() if args.stop_signal_path else None
    robot_model = args.robot_model.strip().lower()
    if args.trajectory_mode in {"robot_path", "robot_explore"} and robot_model not in SUPPORTED_ROBOT_MODELS:
        supported = ", ".join(sorted(SUPPORTED_ROBOT_MODELS))
        raise ValueError(
            f"Unsupported OmniGibson robot model '{args.robot_model}'. "
            f"Supported local models for this adapter: {supported}. "
            "The DREAM reference robot is not an OmniGibson asset yet; use '--robot-model fetch' "
            "until the Ranger Mini V3 + xArm6 asset is imported."
        )
    args.robot_model = robot_model
    dirs = {
        "rgb": output_dir / "rgb",
        "depth": output_dir / "depth_pro_results",
        "intrinsics": output_dir / "intrinsics",
        "camera_pose": output_dir / "camera_pose",
        "world_to_camera": output_dir / "world_to_camera",
    }
    if args.write_live_frame_markers:
        dirs["live_frames"] = output_dir / "live_frames"
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    if args.headless:
        gm.HEADLESS = True
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False

    cfg = make_cfg(
        scene=args.scene,
        image_height=args.image_height,
        image_width=args.image_width,
        quick_load=args.quick_load,
        trajectory_mode=args.trajectory_mode,
        robot_model=robot_model,
    )
    env = og.Environment(configs=cfg)
    sensor = env.external_sensors["dream_cam"]
    robot = env.robots[0] if args.trajectory_mode in {"robot_path", "robot_explore"} else None

    if robot is None:
        for _ in range(args.settle_steps):
            env.step([])
        viewpoints = sample_viewpoints(
            scene=env.scene,
            num_frames=args.num_frames,
            camera_height=args.camera_height,
            seed=args.seed,
            look_mode=args.look_mode,
            pitch_deg=args.pitch_deg,
        )
    elif args.trajectory_mode == "robot_path":
        viewpoints = sample_robot_path_viewpoints(
            scene=env.scene,
            robot=robot,
            num_frames=args.num_frames,
            seed=args.seed,
            camera_height=args.camera_height,
            camera_forward_offset=args.robot_camera_forward_offset,
            camera_lateral_offset=args.robot_camera_lateral_offset,
            look_ahead=args.robot_camera_look_ahead,
            pitch_deg=args.pitch_deg,
            min_path_distance=args.robot_min_path_distance,
            max_attempts=args.robot_path_attempts,
        )
    else:
        viewpoints = sample_robot_exploration_viewpoints(
            scene=env.scene,
            robot=robot,
            num_frames=args.num_frames,
            seed=args.seed,
            camera_height=args.camera_height,
            camera_forward_offset=args.robot_camera_forward_offset,
            camera_lateral_offset=args.robot_camera_lateral_offset,
            look_ahead=args.robot_camera_look_ahead,
            pitch_deg=args.pitch_deg,
            min_goal_distance=args.explore_min_goal_distance,
            goal_candidates=args.explore_goal_candidates,
            max_goals=args.explore_num_goals,
            fallback_min_path_distance=args.robot_min_path_distance,
            fallback_max_attempts=args.robot_path_attempts,
        )

    if robot is not None and viewpoints:
        first = viewpoints[0]
        robot.set_position_orientation(
            position=th.tensor(first["base_position"], dtype=th.float32),
            orientation=th.tensor(first["base_orientation"], dtype=th.float32),
            frame="world",
        )
        sensor.set_position_orientation(
            position=th.tensor(first["position"], dtype=th.float32),
            orientation=th.tensor(first["orientation"], dtype=th.float32),
            frame="world",
        )
        for _ in range(args.settle_steps):
            zero_action = {robot.name: th.zeros(robot.action_dim, dtype=th.float32)}
            env.step(zero_action)
        robot.set_position_orientation(
            position=th.tensor(first["base_position"], dtype=th.float32),
            orientation=th.tensor(first["base_orientation"], dtype=th.float32),
            frame="world",
        )
        sensor.set_position_orientation(
            position=th.tensor(first["position"], dtype=th.float32),
            orientation=th.tensor(first["orientation"], dtype=th.float32),
            frame="world",
        )

    save_capture_map(env.scene, viewpoints, output_dir)
    object_summary = save_object_summary(env, output_dir)

    frames = []
    cameras: dict[str, Any] = {}
    preview_paths = []
    stop_requested = False
    stop_payload: dict[str, Any] | None = None

    robot_trajectory = []
    sensor_config = {
        "trajectory_mode": args.trajectory_mode,
        "sensor_name": "dream_cam",
        "modalities": ["rgb", "depth_linear"],
        "sensor_profile": args.sensor_profile,
        "sensor_fps": args.sensor_fps,
        "image_width": args.image_width,
        "image_height": args.image_height,
        "depth_scale": 1000.0,
        "max_depth_export_m": args.max_depth_export,
        "camera_pose_convention": "camera_pose/*.npy is OpenCV camera-to-world T_wc for DREAM",
        "robot_model": args.robot_model if robot is not None else None,
        "camera_mount": (
            {
                "parent_frame": "robot_base",
                "forward_offset_m": args.robot_camera_forward_offset,
                "lateral_offset_m": args.robot_camera_lateral_offset,
                "height_offset_m": args.camera_height,
                "look_ahead_m": args.robot_camera_look_ahead,
                "pitch_deg": args.pitch_deg,
            }
            if robot is not None
            else {
                "parent_frame": "world",
                "height_m": args.camera_height,
                "look_mode": args.look_mode,
                "pitch_deg": args.pitch_deg,
            }
        ),
        "dream_reference_notes": {
            "hardware": "DREAM reference hardware uses Ranger Mini V3 + xArm6 + Livox MID-360 + Intel RealSense D435i.",
            "rgbd_profile": "DREAM ROS launch files include D435i low profile 424x240x15 and high profile 1280x720x15.",
            "sim_note": "This adapter uses an OmniGibson robot plus an external RGB-D camera driven by robot base poses. Exact Ranger+xArm requires URDF-to-USD import.",
        },
    }
    (output_dir / "sim_sensor_config.json").write_text(
        json.dumps(sensor_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for idx, viewpoint in enumerate(viewpoints):
        if stop_signal_path is not None and stop_signal_path.exists():
            stop_requested = True
            try:
                stop_payload = json.loads(stop_signal_path.read_text(encoding="utf-8"))
            except Exception:
                stop_payload = {"stop_signal_path": str(stop_signal_path)}
            print("[capture] stop requested before next frame:", stop_payload)
            break

        if isinstance(viewpoint, dict):
            if (
                robot is not None
                and args.visualize_robot_motion
                and idx > 0
                and isinstance(viewpoints[idx - 1], dict)
            ):
                visualize_robot_motion_between_viewpoints(
                    robot=robot,
                    sensor=sensor,
                    previous_viewpoint=viewpoints[idx - 1],
                    current_viewpoint=viewpoint,
                    args=args,
                )
            position = viewpoint["position"]
            orientation = viewpoint["orientation"]
            if robot is not None:
                robot.set_position_orientation(
                    position=th.tensor(viewpoint["base_position"], dtype=th.float32),
                    orientation=th.tensor(viewpoint["base_orientation"], dtype=th.float32),
                    frame="world",
                )
        else:
            position, orientation = viewpoint

        sensor.set_position_orientation(
            position=th.tensor(position, dtype=th.float32),
            orientation=th.tensor(orientation, dtype=th.float32),
            frame="world",
        )
        for _ in range(args.render_steps):
            og.sim.render()

        obs, _ = sensor.get_obs()
        rgb = as_numpy(obs["rgb"])
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        depth = as_numpy(obs["depth_linear"]).squeeze().astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth[(depth < 0.0) | (depth > args.max_depth_export)] = 0.0
        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)

        k = as_numpy(sensor.intrinsic_matrix).astype(np.float32)
        camera_pose = camera_pose_opengl_to_opencv(position, orientation)
        world_to_camera = np.linalg.inv(camera_pose).astype(np.float32)

        stem = f"{idx:06d}"
        image_name = f"{stem}.png"
        rgb_path = dirs["rgb"] / image_name
        depth_path = dirs["depth"] / f"{stem}_depth.png"
        depth_vis_path = dirs["depth"] / f"{stem}_depth_vis.png"
        focal_path = dirs["depth"] / f"{stem}_focal.txt"
        intrinsics_path = dirs["intrinsics"] / f"{stem}.npy"
        camera_pose_path = dirs["camera_pose"] / f"{stem}.npy"
        world_to_camera_path = dirs["world_to_camera"] / f"{stem}.npy"

        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(depth_mm).save(depth_path)
        np.save(intrinsics_path, k)
        np.save(camera_pose_path, camera_pose)
        np.save(world_to_camera_path, world_to_camera)
        focal_path.write_text(f"{float(k[0, 0]):.8f}\n", encoding="utf-8")

        finite = depth[depth > 0]
        if finite.size:
            depth_vis = np.clip(depth / max(args.max_depth_export, 1e-6), 0.0, 1.0)
            depth_vis = (depth_vis * 255).astype(np.uint8)
        else:
            depth_vis = np.zeros_like(depth_mm, dtype=np.uint8)
        Image.fromarray(depth_vis).save(depth_vis_path)

        if idx < args.preview_count:
            preview = np.concatenate(
                [
                    rgb,
                    cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2RGB),
                ],
                axis=1,
            )
            preview_path = output_dir / f"preview_{stem}.png"
            Image.fromarray(preview).save(preview_path)
            preview_paths.append(str(preview_path))

        cameras[str(idx)] = {
            "camera_id": idx,
            "model": "PINHOLE",
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "K": k.tolist(),
        }
        frame = {
                "image_id": idx,
                "image_name": image_name,
                "camera_id": idx,
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "camera_model": "PINHOLE",
                "camera_params": [
                    float(k[0, 0]),
                    float(k[1, 1]),
                    float(k[0, 2]),
                    float(k[1, 2]),
                ],
                "rgb_path": str(rgb_path),
                "rgb_link": str(rgb_path),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "world_to_camera_path": str(world_to_camera_path),
                "depth_path": str(depth_path),
                "depth_vis_path": str(depth_vis_path),
                "depth_focal_path": str(focal_path),
                "sim_position": position.astype(float).tolist(),
                "sim_orientation_xyzw_opengl": orientation.astype(float).tolist(),
                "depth_min_m": float(finite.min()) if finite.size else None,
                "depth_median_m": float(np.median(finite)) if finite.size else None,
                "depth_max_m": float(finite.max()) if finite.size else None,
            }
        if isinstance(viewpoint, dict):
            base_pose_path = output_dir / "base_pose" / f"{stem}.npy"
            camera_in_base_path = output_dir / "camera_in_base" / f"{stem}.npy"
            base_pose_path.parent.mkdir(parents=True, exist_ok=True)
            camera_in_base_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(base_pose_path, viewpoint["base_pose"])
            np.save(camera_in_base_path, viewpoint["camera_in_base"])
            frame.update(
                {
                    "trajectory_mode": args.trajectory_mode,
                    "robot_model": args.robot_model,
                    "base_pose_path": str(base_pose_path),
                    "camera_in_base_path": str(camera_in_base_path),
                    "base_position": viewpoint["base_position"].astype(float).tolist(),
                    "base_orientation_xyzw": viewpoint["base_orientation"].astype(float).tolist(),
                    "base_yaw_rad": float(viewpoint["base_yaw"]),
                    "path_index": int(viewpoint["path_index"]),
                    "path_distance_m": float(viewpoint.get("path_distance_m", 0.0)),
                }
            )
            robot_trajectory.append(
                {
                    "frame_id": idx,
                    "image_name": image_name,
                    "base_position": frame["base_position"],
                    "base_orientation_xyzw": frame["base_orientation_xyzw"],
                    "base_yaw_rad": frame["base_yaw_rad"],
                    "camera_position": frame["sim_position"],
                    "camera_orientation_xyzw_opengl": frame["sim_orientation_xyzw_opengl"],
                    "base_pose_path": str(base_pose_path),
                    "camera_in_base_path": str(camera_in_base_path),
                }
            )
        else:
            frame["trajectory_mode"] = "floating_random"

        frames.append(frame)
        if args.write_live_frame_markers:
            marker_path = dirs["live_frames"] / f"{stem}.json"
            marker_path.write_text(
                json.dumps(frame, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if stop_signal_path is not None and stop_signal_path.exists():
            stop_requested = True
            try:
                stop_payload = json.loads(stop_signal_path.read_text(encoding="utf-8"))
            except Exception:
                stop_payload = {"stop_signal_path": str(stop_signal_path)}
            print("[capture] stop requested after frame:", stop_payload)
            break
        print(
            f"[capture] {idx + 1:04d}/{len(viewpoints):04d} {image_name} "
            f"depth_median={frames[-1]['depth_median_m']}"
        )

    if robot_trajectory:
        robot_path_meta = viewpoints[0] if isinstance(viewpoints[0], dict) else {}
        (output_dir / "robot_trajectory.json").write_text(
            json.dumps(
                {
                    "robot_model": args.robot_model,
                    "trajectory_mode": args.trajectory_mode,
                    "num_frames": len(robot_trajectory),
                    "path_distance_m": robot_path_meta.get("path_distance_m"),
                    "path_start": robot_path_meta.get("path_start"),
                    "path_goal": robot_path_meta.get("path_goal"),
                    "exploration_goals": robot_path_meta.get("exploration_goals"),
                    "camera_mount": sensor_config["camera_mount"],
                    "frames": robot_trajectory,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    summary = {
        "scene": args.scene,
        "quick_load": args.quick_load,
        "output_dir": str(output_dir),
        "num_frames": len(frames),
        "image_width": args.image_width,
        "image_height": args.image_height,
        "camera_height": args.camera_height,
        "trajectory_mode": args.trajectory_mode,
        "robot_model": args.robot_model if robot is not None else None,
        "look_mode": args.look_mode,
        "sensor_profile": args.sensor_profile,
        "sensor_fps": args.sensor_fps,
        "pitch_deg": args.pitch_deg,
        "seed": args.seed,
        "depth_scale": 1000.0,
        "depth_type": "OmniGibson depth_linear, saved as uint16 millimeters",
        "camera_pose_convention": "camera_pose/*.npy is OpenCV camera-to-world T_wc for DREAM",
        "object_summary_path": str(output_dir / "omnigibson_objects.json"),
        "sensor_config_path": str(output_dir / "sim_sensor_config.json"),
        "robot_trajectory_path": str(output_dir / "robot_trajectory.json") if robot_trajectory else None,
        "visualize_robot_motion": args.visualize_robot_motion,
        "motion_steps_per_frame": args.motion_steps_per_frame,
        "motion_step_delay": args.motion_step_delay,
        "write_live_frame_markers": args.write_live_frame_markers,
        "stop_requested": stop_requested,
        "stop_payload": stop_payload,
        "num_omnigibson_objects": object_summary["num_objects"],
        "preview_paths": preview_paths,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "frames.json").write_text(
        json.dumps({"summary": summary, "frames": frames}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "cameras.json").write_text(
        json.dumps(cameras, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[done] output_dir:", output_dir)
    print("[done] frames:", len(frames))
    print("[done] summary:", output_dir / "summary.json")
    print("[done] frames_json:", output_dir / "frames.json")

    if stop_requested and args.keep_gui_open_on_stop and not args.headless:
        print("[capture] target-found stop reached; keeping OmniGibson GUI open.")
        print("[capture] Press Ctrl+C in the terminal or close the simulator window when finished.")
        try:
            while True:
                og.sim.render()
                if args.idle_render_delay > 0:
                    time.sleep(args.idle_render_delay)
        except KeyboardInterrupt:
            print("[capture] GUI idle interrupted by user.")

    og.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="hotel_suite_large")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--image-height", type=int, default=240)
    parser.add_argument("--image-width", type=int, default=424)
    parser.add_argument("--camera-height", type=float, default=1.25)
    parser.add_argument("--sensor-profile", default="d435i_low_424x240x15")
    parser.add_argument("--sensor-fps", type=float, default=15.0)
    parser.add_argument(
        "--trajectory-mode",
        choices=["floating_random", "robot_path", "robot_explore"],
        default="floating_random",
    )
    parser.add_argument("--robot-model", default="fetch")
    parser.add_argument("--robot-camera-forward-offset", type=float, default=0.35)
    parser.add_argument("--robot-camera-lateral-offset", type=float, default=0.0)
    parser.add_argument("--robot-camera-look-ahead", type=float, default=2.0)
    parser.add_argument("--robot-min-path-distance", type=float, default=4.0)
    parser.add_argument("--robot-path-attempts", type=int, default=25)
    parser.add_argument("--explore-num-goals", type=int, default=8)
    parser.add_argument("--explore-goal-candidates", type=int, default=24)
    parser.add_argument("--explore-min-goal-distance", type=float, default=2.0)
    parser.add_argument("--visualize-robot-motion", action="store_true")
    parser.add_argument("--motion-steps-per-frame", type=int, default=8)
    parser.add_argument("--motion-step-delay", type=float, default=0.02)
    parser.add_argument("--write-live-frame-markers", action="store_true")
    parser.add_argument("--stop-signal-path", default=None)
    parser.add_argument("--keep-gui-open-on-stop", action="store_true")
    parser.add_argument("--idle-render-delay", type=float, default=0.05)
    parser.add_argument("--look-mode", choices=["center", "random", "mixed"], default="mixed")
    parser.add_argument("--pitch-deg", type=float, default=-8.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--settle-steps", type=int, default=30)
    parser.add_argument("--render-steps", type=int, default=4)
    parser.add_argument("--max-depth-export", type=float, default=8.0)
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--quick-load", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    export_dataset(args)


if __name__ == "__main__":
    main()
