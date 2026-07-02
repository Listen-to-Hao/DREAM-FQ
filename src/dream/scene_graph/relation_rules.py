from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

from dream.scene_graph.schema import DreamSceneGraph, DreamSceneGraphNode, DreamSceneObject


@dataclass
class RelationRuleConfig:
    floor_height: float | None = None
    stand_floor_threshold: float = 0.15
    min_xy_overlap: float = 0.08
    max_on_z_gap: float = 0.45
    min_support_area_ratio: float = 0.05
    min_bottom_contact_ratio: float = 0.0
    bottom_slice_height: float = 0.15
    support_z_tolerance: float = 0.20
    max_part_parent_distance: float = 0.10
    min_close_point_ratio: float = 0.20
    inside_containment_threshold: float = 0.70
    inside_bbox_margin: float = 0.05
    container_classes: set[str] = field(
        default_factory=lambda: {
            "cabinet",
            "drawer",
            "fridge",
            "refrigerator",
            "box",
            "basket",
            "container",
            "shelf",
            "trash bin",
        }
    )
    part_parent_classes: set[str] = field(
        default_factory=lambda: {
            "cabinet",
            "drawer",
            "fridge",
            "refrigerator",
            "box",
            "container",
            "trash bin",
        }
    )
    inside_excluded_child_classes: set[str] = field(
        default_factory=lambda: {
            "table",
            "desk",
            "chair",
            "sofa",
            "bed",
            "cabinet",
            "drawer",
            "fridge",
            "refrigerator",
            "shelf",
            "trash bin",
            "vacuum cleaner",
            "broom",
            "mop",
        }
    )
    non_support_parent_classes: set[str] = field(
        default_factory=lambda: {
            "keyboard",
            "mouse",
            "laptop",
            "book",
            "cup",
            "mug",
            "bottle",
            "remote",
            "phone",
            "cell phone",
            "pen",
            "plate",
            "bowl",
            "paper",
            "notebook",
            "monitor",
            "television",
        }
    )
    general_support_parent_classes: set[str] = field(
        default_factory=lambda: {
            "table",
            "desk",
            "counter",
            "countertop",
            "shelf",
            "cabinet",
            "nightstand",
            "dresser",
            "drawer",
            "bed",
            "sofa",
            "chair",
            "bench",
            "stand",
            "rack",
        }
    )
    large_object_classes: set[str] = field(
        default_factory=lambda: {
            "chair",
            "sofa",
            "bed",
            "table",
            "desk",
            "cabinet",
            "door",
            "shelf",
            "refrigerator",
            "fridge",
            "nightstand",
            "dresser",
        }
    )
    large_object_support_parent_classes: set[str] = field(
        default_factory=lambda: {
            "platform",
            "stand",
            "base",
        }
    )


def _class_name(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def _area_xy(obj: DreamSceneObject) -> float:
    extent = np.maximum(obj.bbox_max[:2] - obj.bbox_min[:2], 0.0)
    return float(max(extent[0] * extent[1], 1e-6))


def _xy_area_ratio(parent: DreamSceneObject, child: DreamSceneObject) -> float:
    return _area_xy(parent) / max(_area_xy(child), 1e-6)


def _xy_overlap_rate(child: DreamSceneObject, parent: DreamSceneObject) -> float:
    inter_min = np.maximum(child.bbox_min[:2], parent.bbox_min[:2])
    inter_max = np.minimum(child.bbox_max[:2], parent.bbox_max[:2])
    inter_extent = np.maximum(inter_max - inter_min, 0.0)
    inter_area = float(inter_extent[0] * inter_extent[1])
    return inter_area / _area_xy(child)


def _points_xy_inside(points: np.ndarray, obj: DreamSceneObject, margin: float = 0.0) -> np.ndarray:
    return (
        (points[:, 0] >= obj.bbox_min[0] - margin)
        & (points[:, 0] <= obj.bbox_max[0] + margin)
        & (points[:, 1] >= obj.bbox_min[1] - margin)
        & (points[:, 1] <= obj.bbox_max[1] + margin)
    )


def _bottom_contact_ratio(
    child: DreamSceneObject,
    parent: DreamSceneObject,
    config: RelationRuleConfig,
) -> float:
    if child.points.shape[0] == 0:
        return 0.0
    bottom_limit = child.lower_z + config.bottom_slice_height
    bottom_points = child.points[child.points[:, 2] <= bottom_limit]
    if bottom_points.shape[0] == 0:
        return 0.0
    xy_inside = _points_xy_inside(bottom_points, parent, margin=0.03)
    z_near = np.abs(bottom_points[:, 2] - parent.upper_z) <= config.support_z_tolerance
    contact = xy_inside & z_near
    return float(np.count_nonzero(contact) / bottom_points.shape[0])


def _can_parent_support_child(
    parent: DreamSceneObject,
    child: DreamSceneObject,
    config: RelationRuleConfig,
) -> tuple[bool, str]:
    parent_class = _class_name(parent.class_name)
    child_class = _class_name(child.class_name)
    if parent_class in config.non_support_parent_classes:
        return False, "parent_class_non_support"
    if child_class in config.large_object_classes and parent_class not in config.large_object_support_parent_classes:
        return False, "large_child_requires_floor_or_large_support"
    if parent_class not in config.general_support_parent_classes and parent_class not in config.large_object_support_parent_classes:
        return False, "parent_class_not_in_support_set"
    area_ratio = _xy_area_ratio(parent, child)
    if area_ratio < config.min_support_area_ratio:
        return False, "parent_area_too_small"
    return True, "support_class_ok"


def _bbox_containment_rate(points: np.ndarray, parent: DreamSceneObject, margin: float) -> float:
    bmin = parent.bbox_min - margin
    bmax = parent.bbox_max + margin
    inside = np.all((points >= bmin) & (points <= bmax), axis=1)
    if points.shape[0] == 0:
        return 0.0
    return float(np.count_nonzero(inside) / points.shape[0])


def _bbox_distance(a: DreamSceneObject, b: DreamSceneObject) -> float:
    delta = np.maximum(np.maximum(a.bbox_min - b.bbox_max, b.bbox_min - a.bbox_max), 0.0)
    return float(np.linalg.norm(delta))


def _estimate_floor_height(objects: list[DreamSceneObject], configured: float | None) -> float:
    if configured is not None:
        return float(configured)
    if not objects:
        return 0.0
    lowers = np.asarray([obj.lower_z for obj in objects], dtype=np.float32)
    return float(np.percentile(lowers, 5))


def _infer_on_parent(
    child: DreamSceneObject,
    candidates: list[DreamSceneObject],
    graph: DreamSceneGraph,
    floor_height: float,
    config: RelationRuleConfig,
) -> tuple[str, str, float, dict[str, Any]]:
    if child.lower_z <= floor_height + config.stand_floor_threshold:
        evidence = {
            "floor_height": round(float(floor_height), 6),
            "child_lower_z": round(float(child.lower_z), 6),
            "stand_floor_threshold": round(float(config.stand_floor_threshold), 6),
        }
        return graph.root_id, "on", 1.0, evidence

    best: tuple[float, DreamSceneObject, dict[str, Any]] | None = None
    for parent in candidates:
        if parent.object_id == child.object_id:
            continue
        if parent.is_part:
            continue
        if graph.would_create_cycle(child.object_id, parent.object_id):
            continue
        can_support, support_reason = _can_parent_support_child(parent, child, config)
        if not can_support:
            continue
        if parent.lower_z > child.lower_z:
            continue
        z_gap = max(0.0, child.lower_z - parent.upper_z)
        if z_gap > config.max_on_z_gap:
            continue
        overlap = _xy_overlap_rate(child, parent)
        if overlap < config.min_xy_overlap:
            continue
        contact_ratio = _bottom_contact_ratio(child, parent, config)
        if config.min_bottom_contact_ratio > 0.0 and contact_ratio < config.min_bottom_contact_ratio:
            continue
        area_ratio = _xy_area_ratio(parent, child)
        score = (
            overlap
            + 0.5 * contact_ratio
            - 0.25 * (z_gap / max(config.max_on_z_gap, 1e-6))
        )
        evidence = {
            "xy_overlap": round(float(overlap), 6),
            "z_gap": round(float(z_gap), 6),
            "child_lower_z": round(float(child.lower_z), 6),
            "parent_upper_z": round(float(parent.upper_z), 6),
            "bottom_contact_ratio": round(float(contact_ratio), 6),
            "min_bottom_contact_ratio": round(float(config.min_bottom_contact_ratio), 6),
            "parent_child_xy_area_ratio": round(float(area_ratio), 6),
            "support_reason": support_reason,
        }
        if best is None or score > best[0]:
            best = (score, parent, evidence)

    if best is None:
        evidence = {
            "reason": "no_support_candidate",
            "floor_height": round(float(floor_height), 6),
            "child_lower_z": round(float(child.lower_z), 6),
        }
        return graph.root_id, "on", 0.35, evidence

    score, parent, evidence = best
    confidence = float(np.clip(0.45 + 0.45 * score, 0.0, 1.0))
    return parent.object_id, "on", confidence, evidence


def _infer_belong_parent(
    part: DreamSceneObject,
    candidates: list[DreamSceneObject],
    graph: DreamSceneGraph,
    config: RelationRuleConfig,
) -> tuple[str | None, float, dict[str, Any]]:
    best: tuple[float, DreamSceneObject, dict[str, Any]] | None = None
    for parent in candidates:
        if parent.object_id == part.object_id or parent.is_part:
            continue
        if _class_name(parent.class_name) not in config.part_parent_classes:
            continue
        if graph.would_create_cycle(part.object_id, parent.object_id):
            continue
        if parent.points.shape[0] < 3 or part.points.shape[0] < 3:
            continue
        nearest = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nearest.fit(parent.points)
        distances, _ = nearest.kneighbors(part.points, return_distance=True)
        distances = distances.reshape(-1)
        close_ratio = float(np.count_nonzero(distances <= config.max_part_parent_distance) / distances.size)
        mean_distance = float(distances.mean())
        bbox_distance = _bbox_distance(part, parent)
        bbox_score = max(0.0, 1.0 - bbox_distance / max(config.max_part_parent_distance, 1e-6))
        score = close_ratio + 0.5 * bbox_score - 0.2 * mean_distance
        evidence = {
            "close_point_ratio": round(close_ratio, 6),
            "mean_distance": round(mean_distance, 6),
            "bbox_distance": round(bbox_distance, 6),
            "max_part_parent_distance": round(float(config.max_part_parent_distance), 6),
        }
        if best is None or score > best[0]:
            best = (score, parent, evidence)

    if best is None:
        return None, 0.0, {"reason": "no_parent_candidate"}
    _score, parent, evidence = best
    close_ratio = float(evidence["close_point_ratio"])
    bbox_distance = float(evidence["bbox_distance"])
    if close_ratio < config.min_close_point_ratio and bbox_distance > config.max_part_parent_distance:
        evidence["reason"] = "below_min_close_point_ratio"
        return None, close_ratio, evidence
    bbox_bonus = max(0.0, 1.0 - bbox_distance / max(config.max_part_parent_distance, 1e-6))
    confidence = float(np.clip(0.35 + close_ratio + 0.25 * bbox_bonus, 0.0, 1.0))
    return parent.object_id, confidence, evidence


def _has_part_child(graph: DreamSceneGraph, node_id: str) -> bool:
    node = graph.nodes[node_id]
    for child_id in node.children:
        child = graph.nodes.get(child_id)
        if child is not None and child.is_part and child.parent_relation == "belong":
            return True
    return False


def _is_container_candidate(graph: DreamSceneGraph, obj: DreamSceneObject, config: RelationRuleConfig) -> bool:
    cls = _class_name(obj.class_name)
    if cls in config.container_classes:
        return True
    return False


def _infer_inside_parent(
    child: DreamSceneObject,
    candidates: list[DreamSceneObject],
    graph: DreamSceneGraph,
    config: RelationRuleConfig,
) -> tuple[str | None, float, dict[str, Any]]:
    best: tuple[float, DreamSceneObject, dict[str, Any]] | None = None
    if _class_name(child.class_name) in config.inside_excluded_child_classes:
        return None, 0.0, {"reason": "child_class_excluded_from_inside"}
    current_parent_id = graph.nodes[child.object_id].parent_id
    for parent in candidates:
        if parent.object_id == child.object_id or parent.is_part:
            continue
        if current_parent_id != parent.object_id:
            continue
        if graph.would_create_cycle(child.object_id, parent.object_id):
            continue
        if not _is_container_candidate(graph, parent, config):
            continue
        parent_extent = np.maximum(parent.bbox_max - parent.bbox_min, 1e-6)
        child_extent = np.maximum(child.bbox_max - child.bbox_min, 1e-6)
        if np.any(child_extent > parent_extent + 2 * config.inside_bbox_margin):
            continue
        containment = _bbox_containment_rate(child.points, parent, config.inside_bbox_margin)
        if containment < config.inside_containment_threshold:
            continue
        center_inside = _bbox_containment_rate(child.center.reshape(1, 3), parent, config.inside_bbox_margin)
        if center_inside < 1.0:
            continue
        volume_ratio = float(np.prod(child_extent) / max(float(np.prod(parent_extent)), 1e-6))
        score = containment - 0.15 * volume_ratio
        evidence = {
            "containment_rate": round(float(containment), 6),
            "volume_ratio": round(float(volume_ratio), 6),
            "inside_bbox_margin": round(float(config.inside_bbox_margin), 6),
            "container_class": parent.class_name,
            "container_has_part_child": _has_part_child(graph, parent.object_id),
        }
        if best is None or score > best[0]:
            best = (score, parent, evidence)

    if best is None:
        return None, 0.0, {"reason": "no_inside_candidate"}
    score, parent, evidence = best
    confidence = float(np.clip(0.45 + 0.5 * score, 0.0, 1.0))
    return parent.object_id, confidence, evidence


def build_scene_graph(
    objects: list[DreamSceneObject],
    config: RelationRuleConfig | None = None,
    graph_id: str = "dream_scene_graph",
) -> DreamSceneGraph:
    config = config or RelationRuleConfig()
    floor_height = _estimate_floor_height(objects, config.floor_height)
    graph = DreamSceneGraph(graph_id=graph_id)
    graph.ensure_root(floor_height=floor_height)

    objects_by_id = {obj.object_id: obj for obj in objects}
    for obj in objects:
        graph.add_node(DreamSceneGraphNode.from_object(obj))

    non_part_objects = [obj for obj in objects if not obj.is_part]
    part_objects = [obj for obj in objects if obj.is_part]

    for obj in sorted(non_part_objects, key=lambda x: x.lower_z):
        parent_id, relation, confidence, evidence = _infer_on_parent(
            obj,
            non_part_objects,
            graph,
            floor_height,
            config,
        )
        graph.attach_child(obj.object_id, parent_id, relation, confidence, evidence)

    for obj in part_objects:
        parent_id, confidence, evidence = _infer_belong_parent(obj, non_part_objects, graph, config)
        if parent_id is not None:
            graph.attach_child(obj.object_id, parent_id, "belong", confidence, evidence)
        else:
            parent_id, relation, confidence, evidence = _infer_on_parent(
                obj,
                non_part_objects,
                graph,
                floor_height,
                config,
            )
            graph.attach_child(obj.object_id, parent_id, relation, confidence, evidence)

    for obj in non_part_objects:
        parent_id, confidence, evidence = _infer_inside_parent(obj, non_part_objects, graph, config)
        if parent_id is not None:
            current_parent = graph.nodes[obj.object_id].parent_id
            if current_parent != parent_id:
                if current_parent is not None:
                    graph.add_secondary_edge(
                        obj.object_id,
                        current_parent,
                        graph.nodes[obj.object_id].parent_relation or "on",
                        graph.nodes[obj.object_id].confidence,
                        {"reason": "previous_primary_relation_before_inside_update"},
                    )
                graph.attach_child(obj.object_id, parent_id, "inside", confidence, evidence)
            else:
                graph.attach_child(obj.object_id, parent_id, "inside", confidence, evidence)

    graph.obs_watermark = max([max(obj.source_obs_ids or [0]) for obj in objects], default=0)
    graph.nodes = dict(sorted(graph.nodes.items(), key=lambda item: item[0]))
    graph.edges.sort(key=lambda edge: (edge.parent_id, edge.relation, edge.child_id))
    return graph


def graph_relation_counts(graph: DreamSceneGraph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edge in graph.edges:
        counts[edge.relation] = counts.get(edge.relation, 0) + 1
    return counts
