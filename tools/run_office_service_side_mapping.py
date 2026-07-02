#!/usr/bin/env python3
"""Run DREAM service-side semantic mapping on the converted office dataset.

The expected input is the output produced by tools/convert_colmap_for_dream.py,
plus Depth Pro files named like:

    depth_pro_results/0001_depth.png
    depth_pro_results/0001_depth_vis.png
    depth_pro_results/0001_focal.txt

Only frames registered by COLMAP in frames.json are used. Extra depth files are
ignored because they do not have COLMAP camera poses.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from dream.mapping.voxel import SparseVoxelMap
from dream.perception.detection.owl import OwlPerception
from dream.perception.encoders.siglip_encoder import MaskSiglipEncoder


DEFAULT_DATASET_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_converted"
)
DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_mapping"
)


def parse_queries(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [q.strip() for q in raw.split(",") if q.strip()]


def load_frames(dataset_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames_path = dataset_dir / "frames.json"
    if not frames_path.exists():
        raise FileNotFoundError(f"Missing frames.json: {frames_path}")
    payload = json.loads(frames_path.read_text())
    frames = payload["frames"] if isinstance(payload, dict) else payload
    summary = payload.get("summary", {}) if isinstance(payload, dict) else {}
    return summary, frames


def attach_depth_paths(
    frames: list[dict[str, Any]],
    dataset_dir: Path,
    depth_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    usable: list[dict[str, Any]] = []
    missing: list[str] = []
    for frame in frames:
        image_name = frame["image_name"]
        stem = Path(image_name).stem
        depth_path = depth_dir / f"{stem}_depth.png"
        if not depth_path.exists():
            missing.append(image_name)
            continue
        next_frame = dict(frame)
        next_frame["depth_path"] = str(depth_path)
        next_frame["depth_vis_path"] = str(depth_dir / f"{stem}_depth_vis.png")
        next_frame["depth_focal_path"] = str(depth_dir / f"{stem}_focal.txt")
        if not next_frame.get("rgb_link"):
            next_frame["rgb_link"] = str(dataset_dir / "rgb" / image_name)
        usable.append(next_frame)
    return usable, missing


def select_frames(
    frames: list[dict[str, Any]],
    stride: int,
    limit: int,
    start_index: int,
) -> list[dict[str, Any]]:
    if stride <= 0:
        raise ValueError("--stride must be positive")
    selected = frames[start_index::stride]
    if limit > 0:
        selected = selected[:limit]
    return selected


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_depth_meters(path: Path, depth_scale: float) -> np.ndarray:
    raw = np.asarray(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    depth = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        depth /= float(depth_scale)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def resize_depth_to_rgb(depth: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    rgb_h, rgb_w = rgb.shape[:2]
    if depth.shape[:2] == (rgb_h, rgb_w):
        return depth
    return cv2.resize(depth, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)


def resize_rgbd_and_k(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    target_height: int,
    target_width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h0, w0 = rgb.shape[:2]
    if target_height <= 0 or target_width <= 0:
        return rgb, depth, K.astype(np.float32)

    rgb_resized = cv2.resize(rgb, (target_width, target_height), interpolation=cv2.INTER_AREA)
    depth_resized = cv2.resize(depth, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

    K_resized = K.astype(np.float32).copy()
    K_resized[0, 0] *= float(target_width) / float(w0)
    K_resized[1, 1] *= float(target_height) / float(h0)
    K_resized[0, 2] *= float(target_width) / float(w0)
    K_resized[1, 2] *= float(target_height) / float(h0)
    return rgb_resized, depth_resized, K_resized


def make_voxel_map(
    output_dir: Path,
    device: str,
    voxel_resolution: float,
    grid_resolution: float,
    max_depth: float,
    min_depth: float,
    obs_min_height: float,
    obs_max_height: float,
    ground_max_height: float,
    obs_min_density: int,
    pad_obstacles: float,
    use_owl_refine: bool,
    compression_features: bool,
) -> SparseVoxelMap:
    encoder = MaskSiglipEncoder(version="so400m", device=device)
    detection = (
        OwlPerception(version="owlv2-L-p14-ensemble", device=device, confidence_threshold=0.05)
        if use_owl_refine
        else None
    )
    return SparseVoxelMap(
        voxel_resolution=voxel_resolution,
        grid_resolution=grid_resolution,
        ground_max_height=ground_max_height,
        obs_min_height=obs_min_height,
        obs_max_height=obs_max_height,
        obs_min_density=obs_min_density,
        smooth_kernel_size=0,
        pad_obstacles=pad_obstacles,
        min_depth=min_depth,
        max_depth=max_depth,
        encoder=encoder,
        detection=detection,
        map_2d_device="cpu",
        device="cpu",
        use_median_filter=False,
        use_derivative_filter=False,
        image_shape=None,
        compression_features=compression_features,
        log=str(output_dir),
        with_mllm_grounding=False,
        with_mllm_verify=False,
    )


def write_ply(path: Path, points: np.ndarray, rgb: np.ndarray, max_points: int) -> int:
    if points.size == 0:
        return 0
    idx = np.arange(points.shape[0])
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=max_points, replace=False)
    points = points[idx]
    rgb = rgb[idx]
    with path.open("w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, rgb):
            f.write(
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )
    return int(points.shape[0])


def localize_queries(
    voxel_map: SparseVoxelMap,
    queries: list[str],
    use_owl_refine: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not queries:
        return results

    points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        return [
            {"query": q, "status": "no_points", "point": None, "obs_id": None, "similarity": None}
            for q in queries
        ]

    obs_counts = voxel_map.semantic_memory._obs_counts.detach().cpu()
    for query in queries:
        alignments = voxel_map.find_alignment_over_model(query)
        if alignments is None or alignments.nelement() == 0:
            results.append(
                {"query": query, "status": "no_alignment", "point": None, "obs_id": None, "similarity": None}
            )
            continue
        alignments_cpu = alignments.detach().cpu().reshape(-1)
        best_idx = int(torch.argmax(alignments_cpu).item())
        best_point = points.detach().cpu()[best_idx].numpy()
        best_obs = int(obs_counts[best_idx].item())
        best_similarity = float(alignments_cpu[best_idx].item())

        result: dict[str, Any] = {
            "query": query,
            "status": "feature_similarity",
            "point": best_point.tolist(),
            "obs_id": best_obs,
            "similarity": best_similarity,
        }

        if use_owl_refine:
            target, debug_text, obs_id, fallback_point = voxel_map.localize_text(
                query, debug=True, return_debug=True
            )
            result["owl_refine_debug"] = debug_text
            result["owl_refine_obs_id"] = None if obs_id is None else int(obs_id)
            result["owl_refine_fallback_point"] = (
                None if fallback_point is None else fallback_point.detach().cpu().numpy().tolist()
            )
            result["owl_refine_point"] = (
                None if target is None else target.detach().cpu().numpy().tolist()
            )
            result["status"] = "owl_refined" if target is not None else "feature_similarity_only"

        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--depth-dir", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu. Defaults to cuda when available.")
    parser.add_argument("--stride", type=int, default=25, help="Use every Nth COLMAP-registered frame.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum selected frames. Use 0 for no limit.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--height", type=int, default=360, help="RGB-D processing height. Use 0 to keep original.")
    parser.add_argument("--width", type=int, default=270, help="RGB-D processing width. Use 0 to keep original.")
    parser.add_argument("--depth-scale", type=float, default=1000.0, help="uint16 depth divisor, e.g. 1000 for mm.")
    parser.add_argument("--min-depth", type=float, default=0.25)
    parser.add_argument("--max-depth", type=float, default=6.0)
    parser.add_argument("--voxel-resolution", type=float, default=0.05)
    parser.add_argument("--grid-resolution", type=float, default=0.10)
    parser.add_argument("--ground-max-height", type=float, default=-0.35)
    parser.add_argument("--obs-min-height", type=float, default=0.20)
    parser.add_argument("--obs-max-height", type=float, default=1.50)
    parser.add_argument("--obs-min-density", type=int, default=3)
    parser.add_argument("--pad-obstacles", type=float, default=0.20)
    parser.add_argument("--queries", default="chair,table,computer,door")
    parser.add_argument("--use-owl-refine", action="store_true")
    parser.add_argument(
        "--no-compress-features",
        action="store_true",
        help="Keep full HWC SigLIP feature maps in observations. This is memory-heavy.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--save-all-obs", action="store_true")
    parser.add_argument("--max-ply-points", type=int, default=200000)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve() if args.depth_dir else dataset_dir / "depth_pro_results"
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    queries = parse_queries(args.queries)

    dataset_summary, frames = load_frames(dataset_dir)
    usable_frames, missing_depth = attach_depth_paths(frames, dataset_dir, depth_dir)
    selected_frames = select_frames(usable_frames, args.stride, args.limit, args.start_index)

    prepared = {
        "dataset_dir": str(dataset_dir),
        "depth_dir": str(depth_dir),
        "output_dir": str(output_dir),
        "source_summary": dataset_summary,
        "registered_frames": len(frames),
        "usable_frames_with_depth": len(usable_frames),
        "missing_depth_count": len(missing_depth),
        "missing_depth_images": missing_depth[:50],
        "selected_frames": len(selected_frames),
        "stride": args.stride,
        "limit": args.limit,
        "start_index": args.start_index,
        "height": args.height,
        "width": args.width,
        "depth_scale": args.depth_scale,
        "queries": queries,
        "use_owl_refine": args.use_owl_refine,
        "compression_features": not args.no_compress_features,
        "note": (
            "Depth is read from *_depth.png and divided by depth_scale. "
            "Depth is resized to the RGB/COLMAP image size before optional downsampling."
        ),
    }
    (output_dir / "frames_with_depth.json").write_text(
        json.dumps({"summary": prepared, "frames": usable_frames}, indent=2, ensure_ascii=False)
    )
    print("[prepare] registered_frames=", len(frames))
    print("[prepare] usable_frames_with_depth=", len(usable_frames))
    print("[prepare] selected_frames=", len(selected_frames))
    print("[prepare] frames_with_depth=", output_dir / "frames_with_depth.json")
    if missing_depth:
        print("[prepare] warning: missing depth for", len(missing_depth), "registered frames")

    if args.prepare_only:
        (output_dir / "run_summary.json").write_text(
            json.dumps(prepared, indent=2, ensure_ascii=False)
        )
        print("[done] prepare-only completed")
        return

    if not selected_frames:
        raise RuntimeError("No frames selected. Check --stride, --limit, and depth files.")

    start_time = time.time()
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
        use_owl_refine=args.use_owl_refine,
        compression_features=not args.no_compress_features,
    )

    frame_logs: list[dict[str, Any]] = []
    for obs_id, frame in enumerate(selected_frames):
        frame_start = time.time()
        rgb_path = Path(frame.get("rgb_link") or frame["rgb_path"])
        depth_path = Path(frame["depth_path"])
        K = np.load(frame["intrinsics_path"]).astype(np.float32)
        camera_pose = np.load(frame["camera_pose_path"]).astype(np.float32)
        base_pose = camera_pose.copy()

        rgb = read_rgb(rgb_path)
        depth = read_depth_meters(depth_path, args.depth_scale)
        depth = resize_depth_to_rgb(depth, rgb)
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
            obs_id=obs_id,
            save_all_obs=args.save_all_obs,
            image_name=frame["image_name"],
            source_image_id=frame["image_id"],
            source_rgb_path=str(rgb_path),
            source_depth_path=str(depth_path),
        )
        frame_log = {
            "obs_id": obs_id,
            "image_name": frame["image_name"],
            "source_image_id": frame["image_id"],
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "rgb_shape": list(rgb.shape),
            "depth_shape": list(depth.shape),
            "depth_min_m": depth_min,
            "depth_median_m": depth_median,
            "depth_max_m": depth_max,
            "seconds": round(time.time() - frame_start, 3),
        }
        frame_logs.append(frame_log)
        depth_median_text = "none" if depth_median is None else f"{depth_median:.3f}m"
        print(
            f"[mapping] {obs_id + 1:04d}/{len(selected_frames):04d} "
            f"{frame['image_name']} depth_median={depth_median_text} "
            f"seconds={frame_log['seconds']}"
        )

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
        json.dumps(query_results, indent=2, ensure_ascii=False)
    )

    run_summary = {
        **prepared,
        "device": device,
        "processed_frames": len(selected_frames),
        "semantic_points": num_points,
        "feature_dim": num_features,
        "ply_points": ply_points,
        "obstacle_cells": int(obstacles.sum().item()),
        "explored_cells": int(explored.sum().item()),
        "semantic_map_path": str(map_path),
        "semantic_memory_sample_ply": str(output_dir / "semantic_memory_sample.ply"),
        "query_results_path": str(output_dir / "query_results.json"),
        "map_debug_image_pattern": str(output_dir / "map_debug_*.png"),
        "frame_logs": frame_logs,
        "seconds_total": round(time.time() - start_time, 3),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False)
    )

    print("[summary] semantic_points=", num_points)
    print("[summary] obstacle_cells=", run_summary["obstacle_cells"])
    print("[summary] explored_cells=", run_summary["explored_cells"])
    for result in query_results:
        print(
            "[query]",
            result["query"],
            "status=",
            result["status"],
            "obs_id=",
            result.get("obs_id"),
            "similarity=",
            None if result.get("similarity") is None else round(result["similarity"], 4),
            "point=",
            None if result.get("point") is None else [round(float(v), 3) for v in result["point"]],
        )
    print("[done] wrote", output_dir / "run_summary.json")


if __name__ == "__main__":
    main()
