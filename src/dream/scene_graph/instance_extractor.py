from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

from dream.scene_graph.schema import DreamSceneObject


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z._-]+", "_", text.strip().lower())
    return slug.strip("_") or "object"


def canonical_class_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split())


def load_name_list(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"Missing class list: {file_path}")
    names: list[str] = []
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            names.append(canonical_class_name(line))
    return names


def merge_names(*groups: Iterable[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for name in group:
            clean = canonical_class_name(name)
            if clean and clean not in seen:
                merged.append(clean)
                seen.add(clean)
    return merged


def load_semantic_map(path: str | Path) -> dict[str, Any]:
    map_path = Path(path).expanduser()
    if not map_path.exists():
        raise FileNotFoundError(f"Missing semantic map: {map_path}")
    with map_path.open("rb") as f:
        data = pickle.load(f)
    required = ["combined_xyz", "combined_feats", "combined_rgb"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"semantic map missing required keys: {missing}")
    return data


def to_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def normalize_rgb(value: Any) -> np.ndarray:
    colors = to_numpy(value)
    if colors.size == 0:
        return colors.astype(np.uint8)
    if colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def topk_indices(scores: np.ndarray, top_k: int, min_score: float) -> np.ndarray:
    if scores.size == 0:
        return np.empty((0,), dtype=np.int64)
    k = min(max(int(top_k), 1), scores.size)
    if k == scores.size:
        indices = np.arange(scores.size, dtype=np.int64)
    else:
        indices = np.argpartition(scores, -k)[-k:].astype(np.int64)
    indices = indices[scores[indices] >= float(min_score)]
    if indices.size == 0:
        return indices
    return indices[np.argsort(scores[indices])[::-1]]


def bbox_iou_3d(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter_extent = np.maximum(inter_max - inter_min, 0.0)
    inter = float(np.prod(inter_extent))
    a_vol = float(np.prod(np.maximum(a_max - a_min, 0.0)))
    b_vol = float(np.prod(np.maximum(b_max - b_min, 0.0)))
    union = a_vol + b_vol - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


@dataclass
class ObjectExtractionConfig:
    topk_per_class: int = 5000
    min_similarity: float = 0.12
    min_score_margin: float = 0.0
    dbscan_eps: float = 0.18
    dbscan_min_samples: int = 12
    min_points_per_object: int = 30
    max_clusters_per_class: int = 0
    max_points_per_object: int = 8000
    robust_bbox_percentile: float = 2.0
    merge_iou_threshold: float = 0.60
    merge_center_distance: float = 0.08
    competitive_class_assignment: bool = False
    competitive_include_part_classes: bool = False
    cross_class_nms_iou_threshold: float = 0.70
    cross_class_nms_center_distance: float = 0.12
    max_total_objects: int = 0
    class_cluster_limits: dict[str, int] = field(default_factory=dict)


def encode_text_feature(encoder: Any, text: str) -> torch.Tensor:
    with torch.no_grad():
        feature = encoder.encode_text(text).detach().cpu().float()
    return F.normalize(feature, p=2, dim=-1)


def encode_text_features(encoder: Any, texts: list[str]) -> torch.Tensor:
    if hasattr(encoder, "encode_batch_text"):
        with torch.no_grad():
            features = encoder.encode_batch_text(texts).detach().cpu().float()
    else:
        features = torch.cat([encode_text_feature(encoder, text) for text in texts], dim=0)
    return F.normalize(features, p=2, dim=-1)


def score_points_for_text(features: torch.Tensor, encoder: Any, class_name: str) -> np.ndarray:
    text_feature = encode_text_feature(encoder, class_name)
    scores = (text_feature @ features.T).reshape(-1)
    return scores.detach().cpu().numpy().astype(np.float32)


def sample_cluster_points(
    points: np.ndarray,
    point_indices: np.ndarray,
    scores: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points, point_indices, scores, colors
    order = np.argsort(scores)[::-1][:max_points]
    sampled_colors = colors[order] if colors is not None else None
    return points[order], point_indices[order], scores[order], sampled_colors


def make_object(
    *,
    class_name: str,
    object_id: str,
    points: np.ndarray,
    point_indices: np.ndarray,
    scores: np.ndarray,
    colors: np.ndarray | None,
    features: np.ndarray | None,
    obs_ids: np.ndarray | None,
    is_part: bool,
    config: ObjectExtractionConfig | None = None,
) -> DreamSceneObject:
    percentile = float(config.robust_bbox_percentile) if config is not None else 0.0
    use_robust_bbox = percentile > 0.0 and points.shape[0] >= 20
    if use_robust_bbox:
        low = np.clip(percentile, 0.0, 49.0)
        high = 100.0 - low
        bbox_min = np.percentile(points, low, axis=0).astype(np.float32)
        bbox_max = np.percentile(points, high, axis=0).astype(np.float32)
        center_mask = np.all((points >= bbox_min) & (points <= bbox_max), axis=1)
        center_points = points[center_mask] if np.any(center_mask) else points
    else:
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        center_points = points
    center = center_points.mean(axis=0)
    raw_bbox_min = points.min(axis=0)
    raw_bbox_max = points.max(axis=0)
    geometry_stats = {
        "bbox_mode": "percentile" if use_robust_bbox else "minmax",
        "robust_bbox_percentile": round(float(percentile), 6) if use_robust_bbox else 0.0,
        "raw_bbox_min": [round(float(x), 6) for x in raw_bbox_min.tolist()],
        "raw_bbox_max": [round(float(x), 6) for x in raw_bbox_max.tolist()],
        "raw_bbox_extent": [round(float(x), 6) for x in (raw_bbox_max - raw_bbox_min).tolist()],
    }
    feature_mean = None
    if features is not None and features.size:
        feature_mean = features.mean(axis=0)
        norm = float(np.linalg.norm(feature_mean))
        if norm > 1e-9:
            feature_mean = feature_mean / norm
    source_obs_ids: list[int] = []
    if obs_ids is not None and obs_ids.size:
        unique, counts = np.unique(obs_ids.astype(np.int64), return_counts=True)
        order = np.argsort(counts)[::-1]
        source_obs_ids = [int(unique[i]) for i in order[:20]]
    score_max = float(scores.max()) if scores.size else 0.0
    score_mean = float(scores.mean()) if scores.size else 0.0
    confidence = score_max
    return DreamSceneObject(
        object_id=object_id,
        class_name=class_name,
        aliases=[],
        is_part=is_part,
        points=points,
        point_indices=point_indices,
        colors=colors,
        feature_mean=feature_mean,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        center=center,
        semantic_score_max=score_max,
        semantic_score_mean=score_mean,
        confidence=confidence,
        source_obs_ids=source_obs_ids,
        geometry_stats=geometry_stats,
    )


def containment_ratio(a: DreamSceneObject, b: DreamSceneObject) -> float:
    inter_min = np.maximum(a.bbox_min, b.bbox_min)
    inter_max = np.minimum(a.bbox_max, b.bbox_max)
    inter_extent = np.maximum(inter_max - inter_min, 0.0)
    inter = float(np.prod(inter_extent))
    a_vol = float(np.prod(np.maximum(a.bbox_max - a.bbox_min, 0.0)))
    if a_vol <= 1e-9:
        return 0.0
    return inter / a_vol


def class_limit(class_name: str, config: ObjectExtractionConfig) -> int:
    limit = int(
        config.class_cluster_limits.get(
            canonical_class_name(class_name),
            config.max_clusters_per_class,
        )
    )
    return limit if limit > 0 else 0


def deduplicate_objects(
    objects: list[DreamSceneObject],
    config: ObjectExtractionConfig,
) -> list[DreamSceneObject]:
    accepted: list[DreamSceneObject] = []
    for obj in sorted(objects, key=lambda x: (x.confidence, x.num_points), reverse=True):
        duplicate = False
        for kept in accepted:
            center_distance = float(np.linalg.norm(obj.center - kept.center))
            iou = bbox_iou_3d(obj.bbox_min, obj.bbox_max, kept.bbox_min, kept.bbox_max)
            same_class = obj.class_name == kept.class_name
            same_class_duplicate = (
                same_class
                and (iou >= config.merge_iou_threshold or center_distance <= config.merge_center_distance)
            )
            cross_class_duplicate = (
                not same_class
                and (
                    iou >= config.cross_class_nms_iou_threshold
                    or center_distance <= config.cross_class_nms_center_distance
                    or containment_ratio(obj, kept) >= config.cross_class_nms_iou_threshold
                    or containment_ratio(kept, obj) >= config.cross_class_nms_iou_threshold
                )
            )
            if same_class_duplicate or cross_class_duplicate:
                duplicate = True
                break
        if not duplicate:
            accepted.append(obj)
            if config.max_total_objects > 0 and len(accepted) >= config.max_total_objects:
                break
    accepted.sort(key=lambda x: (x.class_name, x.object_id))
    counts: dict[str, int] = {}
    for obj in accepted:
        key = slugify(obj.class_name)
        counts[key] = counts.get(key, 0) + 1
        obj.object_id = f"{key}_{counts[key]}"
    return accepted


def build_candidates_for_class(
    *,
    class_name: str,
    selected: np.ndarray,
    points: np.ndarray,
    scores: np.ndarray,
    rgb: np.ndarray | None,
    features_np: np.ndarray,
    obs_ids: np.ndarray | None,
    is_part: bool,
    config: ObjectExtractionConfig,
) -> list[DreamSceneObject]:
    if selected.size < config.dbscan_min_samples:
        return []

    selected_points = points[selected]
    labels = DBSCAN(eps=config.dbscan_eps, min_samples=config.dbscan_min_samples).fit_predict(selected_points)
    candidates: list[DreamSceneObject] = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        mask = labels == label
        if int(mask.sum()) < config.min_points_per_object:
            continue
        cluster_indices = selected[mask]
        cluster_points = points[cluster_indices]
        cluster_scores = scores[cluster_indices]
        cluster_colors = rgb[cluster_indices] if rgb is not None and len(rgb) == len(points) else None
        cluster_features = features_np[cluster_indices]
        cluster_obs_ids = obs_ids[cluster_indices] if obs_ids is not None and len(obs_ids) == len(points) else None
        cluster_points, cluster_indices, cluster_scores, cluster_colors = sample_cluster_points(
            cluster_points,
            cluster_indices,
            cluster_scores,
            cluster_colors,
            config.max_points_per_object,
        )
        object_id = f"{slugify(class_name)}_{len(candidates) + 1}"
        candidates.append(
            make_object(
                class_name=class_name,
                object_id=object_id,
                points=cluster_points,
                point_indices=cluster_indices,
                scores=cluster_scores,
                colors=cluster_colors,
                features=cluster_features,
                obs_ids=cluster_obs_ids,
                is_part=is_part,
                config=config,
            )
        )

    candidates.sort(key=lambda x: (x.confidence, x.num_points), reverse=True)
    limit = class_limit(class_name, config)
    return candidates[:limit] if limit > 0 else candidates


def extract_scene_objects(
    *,
    semantic_map: dict[str, Any],
    class_names: list[str],
    part_class_names: set[str],
    encoder: Any,
    config: ObjectExtractionConfig,
    progress: Any | None = None,
) -> list[DreamSceneObject]:
    points = to_numpy(semantic_map["combined_xyz"], np.float32).reshape((-1, 3))
    rgb = normalize_rgb(semantic_map["combined_rgb"]) if "combined_rgb" in semantic_map else None
    obs_ids = to_numpy(semantic_map.get("obs_id"), np.int64).reshape(-1) if "obs_id" in semantic_map else None
    feature_tensor = torch.as_tensor(to_numpy(semantic_map["combined_feats"], np.float32)).float()
    feature_tensor = F.normalize(feature_tensor, p=2, dim=-1)
    features_np = feature_tensor.detach().cpu().numpy().astype(np.float32)

    objects: list[DreamSceneObject] = []
    competitive_selected: dict[str, np.ndarray] = {}
    competitive_scores: dict[str, np.ndarray] = {}
    competitive_classes = [
        class_name
        for class_name in class_names
        if config.competitive_include_part_classes or canonical_class_name(class_name) not in part_class_names
    ]
    if config.competitive_class_assignment and competitive_classes:
        if progress is not None:
            progress(f"[extract] competitive class assignment over {len(competitive_classes)} classes")
        text_features = encode_text_features(encoder, competitive_classes)
        score_matrix = (text_features @ feature_tensor.T).detach().cpu().numpy().astype(np.float32)
        order = np.argsort(score_matrix, axis=0)
        best_class = order[-1]
        best_scores = np.take_along_axis(score_matrix, best_class.reshape(1, -1), axis=0).reshape(-1)
        if score_matrix.shape[0] > 1:
            second_scores = np.take_along_axis(score_matrix, order[-2].reshape(1, -1), axis=0).reshape(-1)
        else:
            second_scores = np.full_like(best_scores, -1.0)
        margins = best_scores - second_scores
        for class_idx, class_name in enumerate(competitive_classes):
            mask = (
                (best_class == class_idx)
                & (best_scores >= config.min_similarity)
                & (margins >= config.min_score_margin)
            )
            selected = np.flatnonzero(mask).astype(np.int64)
            if selected.size > config.topk_per_class:
                order_for_class = np.argsort(best_scores[selected])[::-1][: config.topk_per_class]
                selected = selected[order_for_class]
            competitive_selected[class_name] = selected
            competitive_scores[class_name] = best_scores

    for class_name in class_names:
        is_part = canonical_class_name(class_name) in part_class_names
        if progress is not None:
            progress(f"[extract] class={class_name}")
        if class_name in competitive_selected:
            scores = competitive_scores[class_name]
            selected = competitive_selected[class_name]
        else:
            scores = score_points_for_text(feature_tensor, encoder, class_name)
            selected = topk_indices(scores, top_k=config.topk_per_class, min_score=config.min_similarity)
        if selected.size < config.dbscan_min_samples:
            if progress is not None:
                progress(f"  skip: selected_points={selected.size}")
            continue

        candidates = build_candidates_for_class(
            class_name=class_name,
            selected=selected,
            points=points,
            scores=scores,
            rgb=rgb,
            features_np=features_np,
            obs_ids=obs_ids,
            is_part=is_part,
            config=config,
        )
        if progress is not None:
            progress(f"  clusters={len(candidates)}")
        objects.extend(candidates)

    return deduplicate_objects(objects, config)
