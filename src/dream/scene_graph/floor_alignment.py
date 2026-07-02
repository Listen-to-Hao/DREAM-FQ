from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from dream.scene_graph.instance_extractor import encode_text_feature, to_numpy, topk_indices


@dataclass
class FloorAlignmentConfig:
    enabled: bool = False
    floor_class_name: str = "floor"
    topk_points: int = 50000
    min_similarity: float = 0.06
    min_candidate_points: int = 300
    max_ransac_points: int = 50000
    ransac_threshold: float = 0.04
    ransac_iterations: int = 1200
    min_inliers: int = 200
    random_seed: int = 7


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return vector
    return vector / norm


def _rotation_from_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = _normalize(source.astype(np.float64))
    target = _normalize(target.astype(np.float64))
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        axis = np.cross(source, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        if np.linalg.norm(axis) <= 1e-9:
            axis = np.cross(source, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        axis = _normalize(axis)
        angle = np.pi
    else:
        axis = _normalize(np.cross(source, target))
        angle = float(np.arccos(dot))

    kx = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


def _fit_plane_from_three(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    p1, p2, p3 = points
    normal = np.cross(p2 - p1, p3 - p1)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        return None
    normal = normal / norm
    d = -float(np.dot(normal, p1))
    return normal, d


def _ransac_plane(
    points: np.ndarray,
    *,
    threshold: float,
    iterations: int,
    min_inliers: int,
    seed: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    if points.shape[0] < 3:
        raise ValueError("Need at least 3 points to fit a floor plane.")

    rng = np.random.default_rng(seed)
    best_normal: np.ndarray | None = None
    best_d = 0.0
    best_inliers = np.empty((0,), dtype=np.int64)

    for _ in range(max(iterations, 1)):
        sample_indices = rng.choice(points.shape[0], size=3, replace=False)
        plane = _fit_plane_from_three(points[sample_indices])
        if plane is None:
            continue
        normal, d = plane
        distances = np.abs(points @ normal + d)
        inliers = np.flatnonzero(distances <= threshold)
        if inliers.size > best_inliers.size:
            best_normal = normal
            best_d = d
            best_inliers = inliers

    if best_normal is None or best_inliers.size < min_inliers:
        raise ValueError(
            "Failed to fit a reliable floor plane: "
            f"inliers={best_inliers.size}, required={min_inliers}."
        )

    inlier_points = points[best_inliers]
    centroid = inlier_points.mean(axis=0)
    centered = inlier_points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = _normalize(vh[-1])
    d = -float(np.dot(normal, centroid))
    distances = np.abs(points @ normal + d)
    inliers = np.flatnonzero(distances <= threshold)
    return normal, d, inliers.astype(np.int64)


def _select_floor_candidates(
    *,
    semantic_map: dict[str, Any],
    encoder: Any,
    config: FloorAlignmentConfig,
    progress: Callable[[str], None] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    xyz = to_numpy(semantic_map["combined_xyz"], np.float32).reshape((-1, 3))
    features = torch.as_tensor(to_numpy(semantic_map["combined_feats"], np.float32)).float()
    features = F.normalize(features, p=2, dim=-1)
    text_feature = encode_text_feature(encoder, config.floor_class_name)
    scores = (text_feature @ features.T).reshape(-1).detach().cpu().numpy().astype(np.float32)
    selected = topk_indices(scores, top_k=config.topk_points, min_score=config.min_similarity)
    relaxed_threshold = False
    if selected.size < config.min_candidate_points:
        relaxed_threshold = True
        k = min(max(config.min_candidate_points, config.topk_points), scores.size)
        selected = np.argsort(scores)[::-1][:k].astype(np.int64)
    candidate_points = xyz[selected]

    if candidate_points.shape[0] > config.max_ransac_points > 0:
        rng = np.random.default_rng(config.random_seed)
        keep = rng.choice(candidate_points.shape[0], size=config.max_ransac_points, replace=False)
        candidate_points = candidate_points[keep]

    info = {
        "floor_class_name": config.floor_class_name,
        "selected_points": int(candidate_points.shape[0]),
        "min_similarity": float(config.min_similarity),
        "score_max": float(scores.max()) if scores.size else 0.0,
        "score_mean_selected": float(scores[selected].mean()) if selected.size else 0.0,
        "relaxed_threshold": relaxed_threshold,
    }
    if progress is not None:
        progress(
            "[floor] candidates="
            f"{info['selected_points']}, score_max={info['score_max']:.4f}, "
            f"score_mean={info['score_mean_selected']:.4f}, relaxed={relaxed_threshold}"
        )
    return candidate_points.astype(np.float32), info


def _apply_alignment_to_semantic_map(
    semantic_map: dict[str, Any],
    transform: np.ndarray,
) -> dict[str, Any]:
    aligned = dict(semantic_map)
    xyz = to_numpy(semantic_map["combined_xyz"], np.float32).reshape((-1, 3))
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    aligned["combined_xyz"] = (xyz @ rotation.T + translation).astype(np.float32)

    if "camera_poses" in semantic_map:
        camera_poses = []
        for pose in semantic_map["camera_poses"]:
            pose_np = to_numpy(pose, np.float32).reshape((4, 4))
            camera_poses.append((transform @ pose_np).astype(np.float32))
        aligned["camera_poses"] = camera_poses

    return aligned


def _make_floor_transform(
    *,
    normal: np.ndarray,
    inlier_points: np.ndarray,
    target_axis: np.ndarray,
) -> tuple[np.ndarray, float]:
    rotation = _rotation_from_vectors(normal, target_axis)
    rotated_floor = inlier_points @ rotation.T
    floor_z = float(np.mean(rotated_floor[:, 2]))
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[2, 3] = -floor_z
    return transform, floor_z


def _aligned_z_distribution(points: np.ndarray, transform: np.ndarray) -> dict[str, float]:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    z = (points @ rotation.T + translation)[:, 2]
    return {
        "min": round(float(np.min(z)), 6),
        "p05": round(float(np.percentile(z, 5)), 6),
        "p25": round(float(np.percentile(z, 25)), 6),
        "median": round(float(np.percentile(z, 50)), 6),
        "p75": round(float(np.percentile(z, 75)), 6),
        "p95": round(float(np.percentile(z, 95)), 6),
        "max": round(float(np.max(z)), 6),
        "above_floor_ratio": round(float(np.count_nonzero(z >= -0.05) / max(z.size, 1)), 6),
    }


def _choose_upright_transform(
    *,
    semantic_map: dict[str, Any],
    normal: np.ndarray,
    inlier_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    xyz = to_numpy(semantic_map["combined_xyz"], np.float32).reshape((-1, 3))
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    candidates: list[tuple[float, np.ndarray, np.ndarray, float, dict[str, float], str]] = []
    for name, oriented_normal in [
        ("normal_to_positive_z", normal),
        ("normal_to_negative_z", -normal),
    ]:
        transform, floor_z = _make_floor_transform(
            normal=oriented_normal,
            inlier_points=inlier_points,
            target_axis=z_axis,
        )
        z_dist = _aligned_z_distribution(xyz, transform)
        score = (
            2.0 * z_dist["above_floor_ratio"]
            + 0.3 * z_dist["median"]
            + 0.1 * z_dist["p75"]
            - 0.1 * abs(z_dist["p05"])
        )
        candidates.append((score, oriented_normal, transform, floor_z, z_dist, name))

    candidates.sort(key=lambda item: item[0], reverse=True)
    _score, oriented_normal, transform, floor_z, z_dist, orientation = candidates[0]
    report = {
        "chosen_orientation": orientation,
        "candidate_z_distributions": {
            item[5]: {"score": round(float(item[0]), 6), **item[4]} for item in candidates
        },
    }
    return oriented_normal, transform, floor_z, {**report, "aligned_z_distribution": z_dist}


def align_semantic_map_to_floor(
    *,
    semantic_map: dict[str, Any],
    encoder: Any,
    config: FloorAlignmentConfig,
    progress: Callable[[str], None] | None = print,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not config.enabled:
        return semantic_map, {"enabled": False}

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    floor_points, candidate_info = _select_floor_candidates(
        semantic_map=semantic_map,
        encoder=encoder,
        config=config,
        progress=log,
    )
    normal, plane_d, inlier_indices = _ransac_plane(
        floor_points,
        threshold=config.ransac_threshold,
        iterations=config.ransac_iterations,
        min_inliers=config.min_inliers,
        seed=config.random_seed,
    )

    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    inlier_points = floor_points[inlier_indices]
    oriented_normal, transform, floor_z, orientation_report = _choose_upright_transform(
        semantic_map=semantic_map,
        normal=normal,
        inlier_points=inlier_points,
    )
    if np.dot(oriented_normal, normal) < 0:
        plane_d = -plane_d

    aligned = _apply_alignment_to_semantic_map(semantic_map, transform.astype(np.float32))
    tilt_degrees = float(np.degrees(np.arccos(np.clip(abs(np.dot(normal, z_axis)), -1.0, 1.0))))
    report = {
        "enabled": True,
        "config": asdict(config),
        "candidate_info": candidate_info,
        "plane_normal_before": [round(float(x), 8) for x in oriented_normal.tolist()],
        "plane_d_before": round(float(plane_d), 8),
        "inlier_count": int(inlier_indices.size),
        "inlier_ratio": round(float(inlier_indices.size / max(floor_points.shape[0], 1)), 6),
        "tilt_degrees": round(tilt_degrees, 6),
        "floor_z_before_translation": round(float(floor_z), 8),
        "transform": transform.astype(float).round(8).tolist(),
        **orientation_report,
    }
    log(
        "[floor] aligned: "
        f"inliers={report['inlier_count']}, ratio={report['inlier_ratio']}, "
        f"tilt={report['tilt_degrees']} deg"
    )
    return aligned, report
