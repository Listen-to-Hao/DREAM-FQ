#!/usr/bin/env python3
"""Incrementally build a DREAM semantic map from a live simulation capture dir.

This script is designed to run in the `dream` conda environment while
tools/export_omnigibson_scene_for_dream.py runs in the `isaacsim51`
environment. The simulator writes one marker json per completed frame; this
process waits for those markers and feeds the RGB-D frame into SparseVoxelMap
immediately.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from run_office_service_side_mapping import (
    localize_queries,
    make_voxel_map,
    parse_queries,
    read_depth_meters,
    read_rgb,
    resize_depth_to_rgb,
    resize_rgbd_and_k,
    write_ply,
)

OPENCV_WINDOW_NAME = "DREAM live mapping"


def find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def choose_tcp_port(requested_port: int, used_ports: set[int] | None = None) -> int:
    if used_ports is None:
        used_ports = set()
    if requested_port > 0:
        return requested_port
    for _ in range(20):
        port = find_free_tcp_port()
        if port not in used_ports:
            return port
    raise RuntimeError("Failed to allocate a free TCP port for Rerun.")


def wait_for_frame_marker(
    capture_dir: Path,
    frame_idx: int,
    timeout_s: float,
    require_marker: bool,
) -> dict[str, Any]:
    stem = f"{frame_idx:06d}"
    marker_path = capture_dir / "live_frames" / f"{stem}.json"
    start = time.time()
    last_error: Exception | None = None

    while True:
        if marker_path.exists():
            try:
                return json.loads(marker_path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_error = exc

        if not require_marker:
            rgb_path = capture_dir / "rgb" / f"{stem}.png"
            depth_path = capture_dir / "depth_pro_results" / f"{stem}_depth.png"
            intrinsics_path = capture_dir / "intrinsics" / f"{stem}.npy"
            camera_pose_path = capture_dir / "camera_pose" / f"{stem}.npy"
            if all(path.exists() for path in [rgb_path, depth_path, intrinsics_path, camera_pose_path]):
                return {
                    "image_id": frame_idx,
                    "image_name": f"{stem}.png",
                    "rgb_path": str(rgb_path),
                    "rgb_link": str(rgb_path),
                    "depth_path": str(depth_path),
                    "intrinsics_path": str(intrinsics_path),
                    "camera_pose_path": str(camera_pose_path),
                    "base_pose_path": str(capture_dir / "base_pose" / f"{stem}.npy"),
                }

        if time.time() - start > timeout_s:
            message = f"Timed out waiting for live frame marker: {marker_path}"
            if last_error is not None:
                message += f" (last read error: {last_error})"
            raise TimeoutError(message)
        time.sleep(0.05)


def load_frame_arrays(frame: dict[str, Any], depth_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_path = Path(frame.get("rgb_link") or frame["rgb_path"])
    depth_path = Path(frame["depth_path"])
    K = np.load(frame["intrinsics_path"]).astype(np.float32)
    camera_pose = np.load(frame["camera_pose_path"]).astype(np.float32)

    base_pose_path = frame.get("base_pose_path")
    if base_pose_path and Path(base_pose_path).exists():
        base_pose = np.load(base_pose_path).astype(np.float32)
    else:
        base_pose = camera_pose.copy()

    rgb = read_rgb(rgb_path)
    depth = read_depth_meters(depth_path, depth_scale)
    depth = resize_depth_to_rgb(depth, rgb)
    return rgb, depth, K, camera_pose, base_pose


def tensor_to_numpy_bool(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(bool)
    return np.asarray(value).astype(bool)


def grid_to_world_points(mask: np.ndarray, grid_origin: np.ndarray, grid_resolution: float, z: float) -> np.ndarray:
    rows, cols = np.where(mask)
    if rows.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    origin = np.asarray(grid_origin.detach().cpu() if isinstance(grid_origin, torch.Tensor) else grid_origin)
    points = np.stack(
        [
            (rows.astype(np.float32) - float(origin[0])) * grid_resolution,
            (cols.astype(np.float32) - float(origin[1])) * grid_resolution,
            np.full(rows.shape, z, dtype=np.float32),
        ],
        axis=1,
    )
    return points.astype(np.float32)


def make_map_vis(
    obstacles: Any,
    explored: Any,
    voxel_map: Any,
    base_pose: np.ndarray,
    target_size: int = 520,
) -> np.ndarray:
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)

    h, w = obstacles_np.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[explored_np] = (150, 150, 150)
    image[obstacles_np] = (40, 40, 230)

    origin = voxel_map.grid_origin.detach().cpu().numpy() if isinstance(voxel_map.grid_origin, torch.Tensor) else np.asarray(voxel_map.grid_origin)
    grid_resolution = float(voxel_map.grid_resolution)
    base_xy = base_pose[:2, 3]
    row = int(base_xy[0] / grid_resolution + origin[0] + 0.5)
    col = int(base_xy[1] / grid_resolution + origin[1] + 0.5)
    if 0 <= row < h and 0 <= col < w:
        cv2.circle(image, (col, row), 5, (0, 255, 255), -1)

    image = cv2.flip(image, 0)
    scale = target_size / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y0 = (target_size - new_h) // 2
    x0 = (target_size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = image
    return canvas


def make_live_panel(
    rgb: np.ndarray,
    depth: np.ndarray,
    map_vis: np.ndarray,
    frame_idx: int,
    expected_frames: int,
    semantic_points: int,
) -> np.ndarray:
    rgb_small = cv2.resize(rgb, (424, 240), interpolation=cv2.INTER_AREA)
    depth_vis = np.clip(depth / max(float(np.nanmax(depth)), 1e-6), 0.0, 1.0)
    depth_vis = (depth_vis * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(cv2.resize(depth_vis, (424, 240)), cv2.COLORMAP_TURBO)
    left = np.concatenate([rgb_small[:, :, ::-1], depth_vis], axis=0)
    right = cv2.resize(map_vis, (480, 480), interpolation=cv2.INTER_NEAREST)
    panel = np.concatenate([left, right], axis=1)
    progress = f"frame {frame_idx + 1}/{expected_frames} | semantic points: {semantic_points}"
    cv2.putText(panel, progress, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "RGB / Depth / DREAM live 2D map", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    return panel


def setup_rerun(
    open_browser: bool,
    output_dir: Path,
    viewer_mode: str,
    grpc_port: int,
    web_port: int,
) -> Any | None:
    if not open_browser:
        print("[live-map] Rerun viewer disabled.")
        return None
    import rerun as rr
    import rerun.blueprint as rrb

    print(f"[live-map] starting Rerun viewer mode={viewer_mode}")
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="DREAM 3D map", origin="/world"),
                rrb.Vertical(
                    rrb.TextDocumentView(name="status", origin="/robot_monologue"),
                    rrb.Spatial2DView(name="rgb", origin="/world/camera/rgb"),
                    rrb.Spatial2DView(name="live_map", origin="/world/live_map"),
                ),
                column_shares=[3, 1],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )
    rr.init("Dream_live_simulated_mapping", spawn=False, default_blueprint=blueprint)
    grpc_port = choose_tcp_port(int(grpc_port))
    if viewer_mode == "native":
        viewer_port = grpc_port
        print("[live-map] Rerun native viewer should open as a separate GUI window.")
        print("[live-map] If it is blank, wait until the first processed frame is logged.")
        print(f"[live-map] Rerun native port: {viewer_port}")
        rr.spawn(port=viewer_port, connect=True, detach_process=True, default_blueprint=blueprint)
    else:
        web_port = choose_tcp_port(int(web_port), used_ports={grpc_port})
        print("[live-map] Rerun web viewer should open in a browser window.")
        server_uri = rr.serve_grpc(grpc_port=grpc_port, server_memory_limit="4GB")
        rr.serve_web_viewer(web_port=web_port, open_browser=True, connect_to=server_uri)
        print(f"[live-map] Rerun grpc uri: {server_uri}")
        print(f"[live-map] Rerun web viewer: http://127.0.0.1:{web_port}")
    rr.send_blueprint(blueprint)
    return True


def prepare_opencv_window(show_opencv: bool) -> bool:
    if not show_opencv:
        print("[live-map] OpenCV live window disabled.")
        return False
    if not os.environ.get("DISPLAY"):
        print("[live-map] DISPLAY is empty; disabling OpenCV live window.")
        return False
    try:
        cv2.namedWindow(OPENCV_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(OPENCV_WINDOW_NAME, 1100, 560)
        cv2.moveWindow(OPENCV_WINDOW_NAME, 20, 40)
        try:
            cv2.setWindowProperty(OPENCV_WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        print(f"[live-map] OpenCV live window active: {OPENCV_WINDOW_NAME}")
        return True
    except Exception as exc:
        print("[live-map] warning: failed to create OpenCV live window:", repr(exc))
        print("[live-map] live_map_latest.png will still be updated on disk.")
        return False


def extract_target_query(instruction: str, explicit_target: str | None = None) -> str:
    if explicit_target and explicit_target.strip():
        return explicit_target.strip().lower()

    text = re.sub(r"\s+", " ", instruction.strip().lower())
    if not text:
        return ""

    patterns = [
        r"(?:find|locate|search for|look for|navigate to|go to)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:closest|nearest|farthest|furthest|farest|on|under|inside|near|next to|beside|left of|right of|in front of|behind|and|then)\b|$)",
        r"(?:pick up|grab|take)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:from|on|under|inside|near|and|then)\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1).strip(" .,:;")
            candidate = re.sub(r"^(the|a|an)\s+", "", candidate)
            if candidate:
                return candidate

    # Conservative fallback: first content phrase before common relational words.
    text = re.sub(r"^(please\s+)?(find|locate|search for|look for|navigate to|go to|pick up|grab|take)\s+", "", text)
    text = re.split(r"\b(closest|nearest|farthest|furthest|farest|on|under|inside|near|and|then|put|place)\b", text)[0]
    return re.sub(r"^(the|a|an)\s+", "", text).strip(" .,:;")


def search_target_in_map(
    voxel_map: Any,
    target_query: str,
    *,
    mode: str,
    similarity_threshold: float,
) -> dict[str, Any]:
    points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        return {
            "found": False,
            "reason": "no_semantic_points",
            "target_query": target_query,
            "best_point": None,
            "best_obs_id": None,
            "best_similarity": None,
        }

    alignments = voxel_map.find_alignment_over_model(target_query)
    if alignments is None or alignments.nelement() == 0:
        return {
            "found": False,
            "reason": "no_alignment",
            "target_query": target_query,
            "best_point": None,
            "best_obs_id": None,
            "best_similarity": None,
        }

    alignments_cpu = alignments.detach().cpu().reshape(-1)
    best_idx = int(torch.argmax(alignments_cpu).item())
    best_similarity = float(alignments_cpu[best_idx].item())
    best_point = points.detach().cpu()[best_idx].numpy().astype(float).tolist()
    obs_counts = voxel_map.semantic_memory._obs_counts.detach().cpu().reshape(-1)
    best_obs_id = int(obs_counts[best_idx].item())
    result: dict[str, Any] = {
        "found": best_similarity >= similarity_threshold,
        "reason": "feature_similarity_threshold",
        "target_query": target_query,
        "best_point": best_point,
        "best_obs_id": best_obs_id,
        "best_similarity": best_similarity,
        "similarity_threshold": similarity_threshold,
        "mode": mode,
    }

    if mode == "dream":
        try:
            localized_point, debug_text, localized_obs_id, fallback_point = voxel_map.localize_text(
                target_query,
                debug=True,
                return_debug=True,
            )
            result["dream_debug_text"] = debug_text
            result["dream_obs_id"] = None if localized_obs_id is None else int(localized_obs_id)
            result["dream_point"] = (
                None
                if localized_point is None
                else localized_point.detach().cpu().numpy().astype(float).tolist()
                if isinstance(localized_point, torch.Tensor)
                else np.asarray(localized_point, dtype=float).tolist()
            )
            result["dream_fallback_point"] = (
                None
                if fallback_point is None
                else fallback_point.detach().cpu().numpy().astype(float).tolist()
                if isinstance(fallback_point, torch.Tensor)
                else np.asarray(fallback_point, dtype=float).tolist()
            )
            result["found"] = bool(result["found"] and result["dream_point"] is not None)
            result["reason"] = "dream_localize_text_and_similarity_threshold"
        except Exception as exc:
            result["dream_error"] = repr(exc)
            result["found"] = False
            result["reason"] = "dream_localize_text_failed"

    return result


def write_stop_signal(capture_dir: Path, output_dir: Path, payload: dict[str, Any]) -> Path:
    stop_path = capture_dir / "stop_capture.json"
    payload = dict(payload)
    payload["stop_signal_path"] = str(stop_path)
    payload["mapping_output_dir"] = str(output_dir)
    stop_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "found_target.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stop_path


def log_found_target_to_rerun(found_result: dict[str, Any], frame_idx: int) -> None:
    try:
        import rerun as rr

        point = found_result.get("dream_point") or found_result.get("best_point")
        if point is not None:
            rr.set_time("frame", sequence=frame_idx)
            rr.log("/world/found_target", rr.Points3D([point], colors=[0, 255, 0], radii=0.22))
            rr.log(
                "/robot_monologue",
                rr.TextDocument(
                    (
                        "# Target found\n"
                        f"- query: {found_result.get('target_query')}\n"
                        f"- point: {[round(float(x), 4) for x in point]}\n"
                        f"- similarity: {found_result.get('best_similarity')}\n"
                    ),
                    media_type=rr.MediaType.MARKDOWN,
                ),
            )
    except Exception as exc:
        print("[live-map] warning: failed to log found target to Rerun:", repr(exc))


def hold_viewers_open(show_opencv: bool, latest_image_path: Path, found_result: dict[str, Any]) -> None:
    print("[live-map] target found; keeping visualization process alive.")
    print("[live-map] Press Ctrl+C in this terminal, or press q/ESC in the OpenCV window, when finished.")
    try:
        while True:
            if show_opencv and latest_image_path.exists():
                image = cv2.imread(str(latest_image_path))
                if image is not None:
                    cv2.putText(
                        image,
                        f"FOUND: {found_result.get('target_query')}  press q to close",
                        (12, image.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(OPENCV_WINDOW_NAME, image)
                    key = cv2.waitKey(100) & 0xFF
                    if key in {ord("q"), 27}:
                        break
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("[live-map] viewer idle interrupted by user.")


def result_object_point(found_result: dict[str, Any]) -> list[float] | None:
    point = found_result.get("dream_fallback_point") or found_result.get("best_point")
    if point is None:
        return None
    return [float(v) for v in point[:3]]


def result_navigation_point(found_result: dict[str, Any]) -> list[float] | None:
    point = found_result.get("dream_point")
    if point is None:
        return None
    return [float(v) for v in point[:3]]


def project_world_point(point: list[float], camera_pose: np.ndarray, K: np.ndarray) -> tuple[int, int, float] | None:
    world = np.asarray([point[0], point[1], point[2], 1.0], dtype=np.float64)
    camera = np.linalg.inv(camera_pose.astype(np.float64)) @ world
    z = float(camera[2])
    if z <= 1e-6:
        return None
    u = float(K[0, 0] * camera[0] / z + K[0, 2])
    v = float(K[1, 1] * camera[1] / z + K[1, 2])
    return int(round(u)), int(round(v)), z


def write_found_2d_visualization(
    *,
    capture_dir: Path,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    max_projected_candidates: int = 700,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    obs_id = found_result.get("best_obs_id")
    if obs_id is None:
        obs_id = found_result.get("dream_obs_id")
    if obs_id is None:
        obs_id = found_result.get("frame_idx", 0)
    obs_id = int(obs_id)
    stem = f"{obs_id:06d}"
    marker_path = capture_dir / "live_frames" / f"{stem}.json"
    if marker_path.exists():
        frame = json.loads(marker_path.read_text(encoding="utf-8"))
    else:
        frame = {
            "rgb_path": str(capture_dir / "rgb" / f"{stem}.png"),
            "rgb_link": str(capture_dir / "rgb" / f"{stem}.png"),
            "intrinsics_path": str(capture_dir / "intrinsics" / f"{stem}.npy"),
            "camera_pose_path": str(capture_dir / "camera_pose" / f"{stem}.npy"),
        }

    rgb_path = Path(frame.get("rgb_link") or frame["rgb_path"])
    K_path = Path(frame["intrinsics_path"])
    camera_pose_path = Path(frame["camera_pose_path"])
    result: dict[str, Any] = {
        "obs_id": obs_id,
        "rgb_path": str(rgb_path),
        "projection_available": False,
    }
    if not (rgb_path.exists() and K_path.exists() and camera_pose_path.exists()):
        return result

    rgb = read_rgb(rgb_path)
    image = rgb[:, :, ::-1].copy()
    K = np.load(K_path).astype(np.float32)
    camera_pose = np.load(camera_pose_path).astype(np.float32)
    h, w = image.shape[:2]
    candidate_projection_count = 0
    try:
        points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
        alignments = voxel_map.find_alignment_over_model(found_result.get("target_query", ""))
        if points is not None and alignments is not None and alignments.nelement() > 0:
            pts = points.detach().cpu().numpy().astype(np.float32)
            scores = alignments.detach().cpu().reshape(-1)
            top_k = min(max_projected_candidates, scores.numel())
            if top_k > 0:
                _, top_indices = torch.topk(scores, k=top_k, largest=True)
                for idx in top_indices.numpy().astype(np.int64):
                    projected = project_world_point(pts[idx].astype(float).tolist(), camera_pose, K)
                    if projected is None:
                        continue
                    u, v, _ = projected
                    if 0 <= u < w and 0 <= v < h:
                        candidate_projection_count += 1
                        cv2.circle(image, (u, v), 2, (0, 165, 255), -1)
    except Exception as exc:
        result["candidate_projection_error"] = repr(exc)

    object_point = result_object_point(found_result)
    nav_point = result_navigation_point(found_result)
    projections: list[dict[str, Any]] = []
    for label, point, color in [
        ("object_point", object_point, (0, 0, 255)),
        ("dream_navigation_point", nav_point, (0, 220, 0)),
    ]:
        if point is None:
            continue
        projected = project_world_point(point, camera_pose, K)
        if projected is None:
            projections.append({"label": label, "point": point, "visible": False})
            continue
        u, v, z = projected
        visible = 0 <= u < w and 0 <= v < h
        projections.append({"label": label, "point": point, "pixel": [u, v], "depth_m": z, "visible": visible})
        if visible:
            cv2.circle(image, (u, v), 13, color, 3)
            cv2.drawMarker(image, (u, v), color, markerType=cv2.MARKER_CROSS, markerSize=28, thickness=3)
            cv2.putText(image, label, (max(0, u - 80), max(24, v - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

    cv2.putText(
        image,
        f"FOUND: {found_result.get('target_query')}  score={float(found_result.get('best_similarity', 0.0)):.3f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    image_path = vis_dir / "target_2d_annotation.png"
    cv2.imwrite(str(image_path), image)
    result.update(
        {
            "projection_available": True,
            "image_path": str(image_path),
            "projections": projections,
            "candidate_projection_count": candidate_projection_count,
        }
    )
    return result


def css_colors(colors: np.ndarray) -> list[str]:
    if colors.size == 0:
        return []
    values = colors
    if values.max() <= 1.0:
        values = values * 255.0
    values = np.clip(values, 0, 255).astype(np.uint8)
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in values]


def write_found_3d_visualization(
    *,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    max_scene_points: int,
    max_highlight_points: int = 1200,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        result["error"] = f"plotly import failed: {exc!r}"
        return result

    points, _, _, colors = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        result["error"] = "semantic memory is empty"
        return result

    pts = points.detach().cpu().numpy().astype(np.float32)
    rgb_values = colors.detach().cpu().numpy() if colors is not None else np.full((pts.shape[0], 3), 180, dtype=np.uint8)
    if max_scene_points > 0 and pts.shape[0] > max_scene_points:
        rng = np.random.default_rng(7)
        sample_idx = rng.choice(np.arange(pts.shape[0]), size=max_scene_points, replace=False)
    else:
        sample_idx = np.arange(pts.shape[0])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=pts[sample_idx, 0],
            y=pts[sample_idx, 1],
            z=pts[sample_idx, 2],
            mode="markers",
            marker=dict(size=2, color=css_colors(rgb_values[sample_idx]), opacity=0.55),
            name="semantic memory sample",
        )
    )

    try:
        alignments = voxel_map.find_alignment_over_model(found_result.get("target_query", ""))
        alignments_cpu = alignments.detach().cpu().reshape(-1)
        top_k = min(max_highlight_points, alignments_cpu.numel())
        if top_k > 0:
            _, top_indices = torch.topk(alignments_cpu, k=top_k, largest=True)
            idx = top_indices.numpy().astype(np.int64)
            fig.add_trace(
                go.Scatter3d(
                    x=pts[idx, 0],
                    y=pts[idx, 1],
                    z=pts[idx, 2],
                    mode="markers",
                    marker=dict(size=4, color="orange", opacity=0.82),
                    name=f"top semantic candidates: {found_result.get('target_query')}",
                )
            )
    except Exception as exc:
        result["highlight_error"] = repr(exc)

    object_point = result_object_point(found_result)
    if object_point is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[object_point[0]],
                y=[object_point[1]],
                z=[object_point[2]],
                mode="markers+text",
                text=["object point"],
                textposition="top center",
                marker=dict(size=9, color="red", symbol="diamond"),
                name="found object point",
            )
        )
    nav_point = result_navigation_point(found_result)
    if nav_point is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[nav_point[0]],
                y=[nav_point[1]],
                z=[nav_point[2]],
                mode="markers+text",
                text=["DREAM navigation point"],
                textposition="top center",
                marker=dict(size=9, color="lime", symbol="diamond"),
                name="DREAM navigation point",
            )
        )

    title = (
        f"Found {found_result.get('target_query')} | "
        f"score={float(found_result.get('best_similarity', 0.0)):.3f} | "
        f"frames={found_result.get('processed_frames')}"
    )
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=0, r=0, b=0, t=48),
        legend=dict(itemsizing="constant"),
    )
    html_path = vis_dir / "target_3d.html"
    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
    result["html_path"] = str(html_path)
    return result


def write_found_visualizations(
    *,
    capture_dir: Path,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    latest_map_image: Path,
    max_scene_points: int,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    two_d = write_found_2d_visualization(
        capture_dir=capture_dir,
        output_dir=output_dir,
        voxel_map=voxel_map,
        found_result=found_result,
    )
    three_d = write_found_3d_visualization(
        output_dir=output_dir,
        voxel_map=voxel_map,
        found_result=found_result,
        max_scene_points=max_scene_points,
    )
    summary = {
        "found_result": found_result,
        "two_d": two_d,
        "three_d": three_d,
        "live_map_latest": str(latest_map_image),
    }
    (vis_dir / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    image_rel = "target_2d_annotation.png" if Path(two_d.get("image_path", "")).exists() else ""
    html_3d_rel = "target_3d.html" if Path(three_d.get("html_path", "")).exists() else ""
    index_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>DREAM Found Target</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f7f7; color: #222; }}
    .panel {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    img {{ max-width: 100%; border: 1px solid #ccc; }}
    code {{ background: #eee; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="panel">
    <h2>DREAM Found Target</h2>
    <p><b>Instruction:</b> {html.escape(str(found_result.get("instruction", "")))}</p>
    <p><b>Target query:</b> <code>{html.escape(str(found_result.get("target_query", "")))}</code></p>
    <p><b>Best similarity:</b> {float(found_result.get("best_similarity", 0.0)):.4f}</p>
    <p><b>Processed frames:</b> {html.escape(str(found_result.get("processed_frames", "")))}</p>
    <p><b>Object point:</b> <code>{html.escape(str(result_object_point(found_result)))}</code></p>
    <p><b>DREAM navigation point:</b> <code>{html.escape(str(result_navigation_point(found_result)))}</code></p>
  </div>
  <div class="panel">
    <h3>2D Annotation</h3>
    {"<img src='" + image_rel + "'>" if image_rel else "<p>2D projection unavailable.</p>"}
  </div>
  <div class="panel">
    <h3>3D Visualization</h3>
    {"<p><a href='" + html_3d_rel + "'>Open interactive 3D point cloud</a></p><iframe src='" + html_3d_rel + "' width='100%' height='720'></iframe>" if html_3d_rel else "<p>3D visualization unavailable.</p>"}
  </div>
  <div class="panel">
    <h3>Files</h3>
    <p><a href="result_summary.json">result_summary.json</a></p>
  </div>
</body>
</html>
"""
    index_path = vis_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    summary["index_html"] = str(index_path)
    return summary


def log_rerun(
    visualizer: Any | None,
    voxel_map: Any,
    rgb: np.ndarray,
    map_vis: np.ndarray,
    base_pose: np.ndarray,
    frame_idx: int,
    expected_frames: int,
    max_points: int,
    point_radius: float,
) -> None:
    if visualizer is None:
        return

    import rerun as rr

    rr.set_time("frame", sequence=frame_idx)
    rr.log("/world/camera/rgb", rr.Image(rgb))
    rr.log("/world/live_map", rr.Image(map_vis[:, :, ::-1]))
    rr.log(
        "/robot_monologue",
        rr.TextDocument(
            (
                "# DREAM live simulated mapping\n"
                f"- frame: {frame_idx + 1}/{expected_frames}\n"
                "- source: OmniGibson RGB-D stream\n"
                "- mode: incremental SparseVoxelMap update\n"
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )

    points, _, _, colors = voxel_map.semantic_memory.get_pointcloud()
    if points is not None and colors is not None and points.nelement() > 0:
        pts = points.detach().cpu().numpy()
        rgb_values = colors.detach().cpu().numpy().astype(np.uint8)
        if max_points > 0 and pts.shape[0] > max_points:
            rng = np.random.default_rng(frame_idx)
            idx = rng.choice(np.arange(pts.shape[0]), size=max_points, replace=False)
            pts = pts[idx]
            rgb_values = rgb_values[idx]
        rr.log("/world/point_cloud", rr.Points3D(positions=pts, colors=rgb_values, radii=point_radius))

    obstacles, explored = voxel_map.get_2d_map()
    grid_origin = voxel_map.grid_origin
    grid_resolution = float(voxel_map.grid_resolution)
    obs_pts = grid_to_world_points(tensor_to_numpy_bool(obstacles), grid_origin, grid_resolution, z=0.02)
    exp_pts = grid_to_world_points(tensor_to_numpy_bool(explored), grid_origin, grid_resolution, z=-0.02)
    if exp_pts.size:
        rr.log("/world/explored", rr.Points3D(positions=exp_pts, colors=[180, 180, 180], radii=0.025))
    if obs_pts.size:
        rr.log("/world/obstacles", rr.Points3D(positions=obs_pts, colors=[255, 0, 0], radii=0.045))

    rr.log(
        "/world/robot",
        rr.Transform3D(
            translation=base_pose[:3, 3],
            mat3x3=base_pose[:3, :3],
            axis_length=0.35,
        ),
    )
    rr.log("/world/robot/blob", rr.Points3D([base_pose[:3, 3]], colors=[255, 255, 0], radii=0.12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=424)
    parser.add_argument("--depth-scale", type=float, default=1000.0)
    parser.add_argument("--min-depth", type=float, default=0.25)
    parser.add_argument("--max-depth", type=float, default=3.5)
    parser.add_argument("--voxel-resolution", type=float, default=0.05)
    parser.add_argument("--grid-resolution", type=float, default=0.10)
    parser.add_argument("--ground-max-height", type=float, default=-0.35)
    parser.add_argument("--obs-min-height", type=float, default=0.20)
    parser.add_argument("--obs-max-height", type=float, default=1.50)
    parser.add_argument("--obs-min-density", type=int, default=3)
    parser.add_argument("--pad-obstacles", type=float, default=0.20)
    parser.add_argument("--queries", default="bed,door,desk,toilet,shelf,chair,table,computer")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--target-query", default="")
    parser.add_argument("--stop-on-found", action="store_true")
    parser.add_argument("--search-mode", choices=["feature", "dream"], default="feature")
    parser.add_argument("--found-similarity-threshold", type=float, default=0.10)
    parser.add_argument("--found-min-frames", type=int, default=3)
    parser.add_argument("--found-min-semantic-points", type=int, default=100)
    parser.add_argument("--found-check-every", type=int, default=1)
    parser.add_argument("--keep-viewers-open-on-found", action="store_true")
    parser.add_argument("--use-owl-refine", action="store_true")
    parser.add_argument("--no-compress-features", action="store_true")
    parser.add_argument("--save-all-obs", action="store_true")
    parser.add_argument("--wait-timeout", type=float, default=900.0)
    parser.add_argument("--require-markers", action="store_true")
    parser.add_argument("--open-rerun", action="store_true")
    parser.add_argument("--rerun-viewer", choices=["browser", "native"], default="browser")
    parser.add_argument("--rerun-grpc-port", type=int, default=0)
    parser.add_argument("--rerun-web-port", type=int, default=0)
    parser.add_argument("--show-opencv", action="store_true")
    parser.add_argument("--rerun-every", type=int, default=1)
    parser.add_argument("--opencv-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--max-rerun-points", type=int, default=120000)
    parser.add_argument("--max-ply-points", type=int, default=200000)
    parser.add_argument("--rerun-point-radius", type=float, default=0.015)
    args = parser.parse_args()

    capture_dir = Path(args.capture_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    show_opencv = prepare_opencv_window(bool(args.show_opencv))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    queries = parse_queries(args.queries)
    target_query = extract_target_query(args.instruction, args.target_query)
    stop_on_found = bool(args.stop_on_found and target_query)

    if args.stop_on_found and not target_query:
        raise ValueError("--stop-on-found requires --instruction or --target-query.")
    if args.instruction:
        print("[live-map] instruction:", args.instruction)
        print("[live-map] target_query:", target_query)

    voxel_map = make_voxel_map(
        output_dir=output_dir,
        device=device,
        voxel_resolution=args.voxel_resolution,
        grid_resolution=args.grid_resolution,
        max_depth=args.max_depth,
        min_depth=args.min_depth,
        obs_min_height=args.obs_min_height,
        obs_max_height=args.obs_max_height,
        ground_max_height=args.ground_max_height,
        obs_min_density=args.obs_min_density,
        pad_obstacles=args.pad_obstacles,
        use_owl_refine=args.use_owl_refine or args.search_mode == "dream",
        compression_features=not args.no_compress_features,
    )

    visualizer = setup_rerun(
        args.open_rerun,
        output_dir,
        args.rerun_viewer,
        args.rerun_grpc_port,
        args.rerun_web_port,
    )
    frame_logs: list[dict[str, Any]] = []
    search_checks: list[dict[str, Any]] = []
    search_checks_path = output_dir / "search_checks.jsonl"
    if search_checks_path.exists():
        search_checks_path.unlink()
    start_time = time.time()
    processed = 0
    found_result: dict[str, Any] | None = None

    try:
        for frame_idx in range(args.expected_frames):
            frame = wait_for_frame_marker(
                capture_dir=capture_dir,
                frame_idx=frame_idx,
                timeout_s=args.wait_timeout,
                require_marker=args.require_markers,
            )
            frame_start = time.time()
            rgb, depth, K, camera_pose, base_pose = load_frame_arrays(frame, args.depth_scale)
            rgb, depth, K = resize_rgbd_and_k(rgb, depth, K, args.height, args.width)

            finite = depth[np.isfinite(depth) & (depth > 0)]
            depth_min = float(finite.min()) if finite.size else None
            depth_median = float(np.median(finite)) if finite.size else None
            depth_max = float(finite.max()) if finite.size else None

            voxel_map.process_rgbd_images(
                rgb=rgb,
                depth=depth.astype(np.float32),
                intrinsics=K,
                camera_pose=camera_pose,
                base_pose=base_pose,
                tracking_in_map_pose=np.eye(4, dtype=np.float32),
                camera_in_tracking_pose=np.eye(4, dtype=np.float32),
                base_in_tracking_pose=np.eye(4, dtype=np.float32),
                obs_id=frame_idx,
                save_all_obs=args.save_all_obs,
                image_name=frame.get("image_name", f"{frame_idx:06d}.png"),
                source_image_id=frame.get("image_id", frame_idx),
                source_rgb_path=frame.get("rgb_link") or frame.get("rgb_path"),
                source_depth_path=frame.get("depth_path"),
            )

            points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
            semantic_points = 0 if points is None else int(points.shape[0])
            feature_dim = 0 if features is None else int(features.shape[-1])
            obstacles, explored = voxel_map.get_2d_map()
            map_vis = make_map_vis(obstacles, explored, voxel_map, base_pose)

            if args.open_rerun and frame_idx % max(1, args.rerun_every) == 0:
                log_rerun(
                    visualizer=visualizer,
                    voxel_map=voxel_map,
                    rgb=rgb,
                    map_vis=map_vis,
                    base_pose=base_pose,
                    frame_idx=frame_idx,
                    expected_frames=args.expected_frames,
                    max_points=args.max_rerun_points,
                    point_radius=args.rerun_point_radius,
                )

            search_result = None
            should_check_target = (
                stop_on_found
                and processed + 1 >= max(1, args.found_min_frames)
                and semantic_points >= max(0, args.found_min_semantic_points)
                and frame_idx % max(1, args.found_check_every) == 0
            )
            if should_check_target:
                search_result = search_target_in_map(
                    voxel_map,
                    target_query,
                    mode=args.search_mode,
                    similarity_threshold=args.found_similarity_threshold,
                )
                search_result.update(
                    {
                        "instruction": args.instruction,
                        "frame_idx": frame_idx,
                        "processed_frames": processed + 1,
                        "semantic_points": semantic_points,
                    }
                )
                search_checks.append(search_result)
                with search_checks_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(search_result, ensure_ascii=False) + "\n")
                (output_dir / "latest_search_result.json").write_text(
                    json.dumps(search_result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                best_similarity = search_result.get("best_similarity")
                best_similarity_text = "none" if best_similarity is None else f"{float(best_similarity):.4f}"
                print(
                    "[live-map] target check "
                    f"query={target_query!r} frame={frame_idx + 1}/{args.expected_frames} "
                    f"found={search_result.get('found')} "
                    f"best_similarity={best_similarity_text} "
                    f"threshold={args.found_similarity_threshold:.4f} "
                    f"reason={search_result.get('reason')}"
                )
                if search_result.get("found"):
                    found_result = search_result
                    stop_path = write_stop_signal(capture_dir, output_dir, search_result)
                    print("[live-map] target found; wrote stop signal:", stop_path)
                    if args.open_rerun:
                        log_found_target_to_rerun(search_result, frame_idx)

            if show_opencv and frame_idx % max(1, args.opencv_every) == 0:
                panel = make_live_panel(
                    rgb=rgb,
                    depth=depth,
                    map_vis=map_vis,
                    frame_idx=frame_idx,
                    expected_frames=args.expected_frames,
                    semantic_points=semantic_points,
                )
                cv2.imwrite(str(output_dir / "live_map_latest.png"), panel)
                try:
                    cv2.imshow(OPENCV_WINDOW_NAME, panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        print("[live-map] user requested stop from OpenCV window.")
                        break
                except Exception as exc:
                    print("[live-map] warning: OpenCV live window failed during imshow:", repr(exc))
                    show_opencv = False
            else:
                cv2.imwrite(str(output_dir / "live_map_latest.png"), map_vis)

            frame_log = {
                "obs_id": frame_idx,
                "image_name": frame.get("image_name", f"{frame_idx:06d}.png"),
                "rgb_path": frame.get("rgb_link") or frame.get("rgb_path"),
                "depth_path": frame.get("depth_path"),
                "depth_min_m": depth_min,
                "depth_median_m": depth_median,
                "depth_max_m": depth_max,
                "semantic_points": semantic_points,
                "feature_dim": feature_dim,
                "search_result": search_result,
                "seconds": round(time.time() - frame_start, 3),
            }
            frame_logs.append(frame_log)
            processed += 1

            status = {
                "processed_frames": processed,
                "expected_frames": args.expected_frames,
                "latest_frame": frame_log,
                "semantic_points": semantic_points,
                "seconds_total": round(time.time() - start_time, 3),
                "semantic_map_live_path": str(output_dir / "semantic_map_live.pkl"),
                "latest_map_image": str(output_dir / "live_map_latest.png"),
            }
            (output_dir / "live_status.json").write_text(
                json.dumps(status, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if args.save_every > 0 and processed % args.save_every == 0:
                voxel_map.write_to_pickle(str(output_dir / "semantic_map_live.pkl"))

            depth_text = "none" if depth_median is None else f"{depth_median:.3f}m"
            print(
                f"[live-map] {processed:04d}/{args.expected_frames:04d} "
                f"{frame_log['image_name']} depth_median={depth_text} "
                f"semantic_points={semantic_points} seconds={frame_log['seconds']}"
            )
            if found_result is not None:
                break

    finally:
        if show_opencv and not (found_result is not None and args.keep_viewers_open_on_found):
            cv2.destroyAllWindows()

    points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
    if points is None:
        num_points = 0
        num_features = 0
        ply_points = 0
    else:
        num_points = int(points.shape[0])
        num_features = int(features.shape[-1])
        ply_points = write_ply(
            output_dir / "semantic_memory_sample.ply",
            points.detach().cpu().numpy(),
            rgb_values.detach().cpu().numpy(),
            args.max_ply_points,
        )

    obstacles, explored = voxel_map.get_2d_map(debug=True)
    map_path = output_dir / "semantic_map.pkl"
    voxel_map.write_to_pickle(str(map_path))

    query_results = localize_queries(voxel_map, queries, args.use_owl_refine)
    (output_dir / "query_results.json").write_text(
        json.dumps(query_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    found_visualization: dict[str, Any] | None = None
    if found_result is not None:
        found_visualization = write_found_visualizations(
            capture_dir=capture_dir,
            output_dir=output_dir,
            voxel_map=voxel_map,
            found_result=found_result,
            latest_map_image=output_dir / "live_map_latest.png",
            max_scene_points=min(args.max_rerun_points, 80000),
        )
        found_payload_path = output_dir / "found_target.json"
        found_payload = dict(found_result)
        found_payload["visualization"] = found_visualization
        found_payload_path.write_text(json.dumps(found_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        index_path = found_visualization.get("index_html") if found_visualization else None
        if index_path:
            print("[live-map] found target visualization:", index_path)

    run_summary = {
        "capture_dir": str(capture_dir),
        "output_dir": str(output_dir),
        "device": device,
        "expected_frames": args.expected_frames,
        "processed_frames": processed,
        "semantic_points": num_points,
        "feature_dim": num_features,
        "ply_points": ply_points,
        "obstacle_cells": int(obstacles.sum().item()),
        "explored_cells": int(explored.sum().item()),
        "semantic_map_path": str(map_path),
        "semantic_memory_sample_ply": str(output_dir / "semantic_memory_sample.ply"),
        "query_results_path": str(output_dir / "query_results.json"),
        "live_status_path": str(output_dir / "live_status.json"),
        "latest_map_image": str(output_dir / "live_map_latest.png"),
        "search_checks_path": str(search_checks_path) if search_checks else None,
        "search_checks": search_checks,
        "found_visualization": found_visualization,
        "queries": queries,
        "instruction": args.instruction,
        "target_query": target_query,
        "stop_on_found": stop_on_found,
        "search_mode": args.search_mode,
        "found_result": found_result,
        "frame_logs": frame_logs,
        "seconds_total": round(time.time() - start_time, 3),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[live-map] done:", output_dir / "run_summary.json")

    if found_result is not None and args.keep_viewers_open_on_found:
        hold_viewers_open(
            show_opencv=show_opencv,
            latest_image_path=output_dir / "live_map_latest.png",
            found_result=found_result,
        )
        if show_opencv:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
