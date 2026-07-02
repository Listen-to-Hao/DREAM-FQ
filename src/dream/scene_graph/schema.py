from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _array(value: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def _json_array(value: Any, digits: int = 6) -> list[float]:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    return [round(float(x), digits) for x in arr.tolist()]


def _json_ints(value: Any, limit: int | None = None) -> list[int]:
    arr = np.asarray(value, dtype=np.int64).reshape(-1)
    if limit is not None:
        arr = arr[:limit]
    return [int(x) for x in arr.tolist()]


@dataclass
class DreamSceneObject:
    object_id: str
    class_name: str
    points: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    center: np.ndarray
    point_indices: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))
    colors: np.ndarray | None = None
    aliases: list[str] = field(default_factory=list)
    is_part: bool = False
    semantic_score_max: float = 0.0
    semantic_score_mean: float = 0.0
    confidence: float = 0.0
    feature_mean: np.ndarray | None = None
    source_obs_ids: list[int] = field(default_factory=list)
    geometry_stats: dict[str, Any] = field(default_factory=dict)
    state: str = "active"
    version: int = 1
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.points = _array(self.points).reshape((-1, 3))
        self.bbox_min = _array(self.bbox_min, (3,))
        self.bbox_max = _array(self.bbox_max, (3,))
        self.center = _array(self.center, (3,))
        self.point_indices = np.asarray(self.point_indices, dtype=np.int64).reshape(-1)
        if self.colors is not None:
            self.colors = np.asarray(self.colors)
        if self.feature_mean is not None:
            self.feature_mean = np.asarray(self.feature_mean, dtype=np.float32).reshape(-1)

    @property
    def extent(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def lower_z(self) -> float:
        return float(self.bbox_min[2])

    @property
    def upper_z(self) -> float:
        return float(self.bbox_max[2])

    def to_dict(self, include_points: bool = False, point_index_limit: int = 200) -> dict[str, Any]:
        data: dict[str, Any] = {
            "object_id": self.object_id,
            "class_name": self.class_name,
            "aliases": list(self.aliases),
            "is_part": bool(self.is_part),
            "num_points": self.num_points,
            "bbox_min": _json_array(self.bbox_min),
            "bbox_max": _json_array(self.bbox_max),
            "bbox_extent": _json_array(self.extent),
            "center": _json_array(self.center),
            "semantic_score_max": round(float(self.semantic_score_max), 6),
            "semantic_score_mean": round(float(self.semantic_score_mean), 6),
            "confidence": round(float(self.confidence), 6),
            "source_obs_ids": [int(x) for x in self.source_obs_ids[:50]],
            "geometry_stats": self.geometry_stats,
            "state": self.state,
            "version": int(self.version),
            "updated_at": float(self.updated_at),
            "point_indices_sample": _json_ints(self.point_indices, limit=point_index_limit),
        }
        if include_points:
            data["points"] = self.points.astype(float).round(6).tolist()
            if self.colors is not None:
                data["colors"] = np.asarray(self.colors).tolist()
        return data


@dataclass
class RelationEdge:
    child_id: str
    parent_id: str
    relation: str
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_id": self.child_id,
            "parent_id": self.parent_id,
            "relation": self.relation,
            "confidence": round(float(self.confidence), 6),
            "evidence": self.evidence,
        }


@dataclass
class DreamSceneGraphNode:
    node_id: str
    class_name: str
    object_id: str | None = None
    parent_id: str | None = None
    parent_relation: str | None = None
    children: list[str] = field(default_factory=list)
    is_part: bool = False
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bbox_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bbox_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    nav_pose: list[float] | None = None
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.center = _array(self.center, (3,))
        self.bbox_min = _array(self.bbox_min, (3,))
        self.bbox_max = _array(self.bbox_max, (3,))

    @classmethod
    def from_object(cls, obj: DreamSceneObject) -> "DreamSceneGraphNode":
        return cls(
            node_id=obj.object_id,
            object_id=obj.object_id,
            class_name=obj.class_name,
            is_part=obj.is_part,
            center=obj.center,
            bbox_min=obj.bbox_min,
            bbox_max=obj.bbox_max,
            confidence=obj.confidence,
            evidence={
                "num_points": obj.num_points,
                "semantic_score_max": round(float(obj.semantic_score_max), 6),
                "semantic_score_mean": round(float(obj.semantic_score_mean), 6),
                "geometry_stats": obj.geometry_stats,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "object_id": self.object_id,
            "class_name": self.class_name,
            "parent_id": self.parent_id,
            "parent_relation": self.parent_relation,
            "children": list(self.children),
            "is_part": bool(self.is_part),
            "center": _json_array(self.center),
            "bbox_min": _json_array(self.bbox_min),
            "bbox_max": _json_array(self.bbox_max),
            "nav_pose": self.nav_pose,
            "confidence": round(float(self.confidence), 6),
            "evidence": self.evidence,
        }


@dataclass
class DreamSceneGraph:
    graph_id: str
    root_id: str = "floor_0"
    nodes: dict[str, DreamSceneGraphNode] = field(default_factory=dict)
    edges: list[RelationEdge] = field(default_factory=list)
    secondary_edges: list[RelationEdge] = field(default_factory=list)
    map_version: int = 1
    obs_watermark: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def add_node(self, node: DreamSceneGraphNode) -> None:
        self.nodes[node.node_id] = node
        self.updated_at = time.time()

    def ensure_root(self, floor_height: float = 0.0) -> None:
        if self.root_id not in self.nodes:
            self.add_node(
                DreamSceneGraphNode(
                    node_id=self.root_id,
                    class_name="floor",
                    object_id=None,
                    center=np.array([0.0, 0.0, floor_height], dtype=np.float32),
                    bbox_min=np.array([0.0, 0.0, floor_height], dtype=np.float32),
                    bbox_max=np.array([0.0, 0.0, floor_height], dtype=np.float32),
                    confidence=1.0,
                    evidence={"floor_height": float(floor_height)},
                )
            )

    def attach_child(
        self,
        child_id: str,
        parent_id: str,
        relation: str,
        confidence: float,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if child_id not in self.nodes:
            raise KeyError(f"Missing child node: {child_id}")
        if parent_id not in self.nodes:
            raise KeyError(f"Missing parent node: {parent_id}")
        child = self.nodes[child_id]
        if child.parent_id and child.parent_id in self.nodes:
            old_children = self.nodes[child.parent_id].children
            if child_id in old_children:
                old_children.remove(child_id)
        child.parent_id = parent_id
        child.parent_relation = relation
        child.evidence["parent_relation"] = {
            "relation": relation,
            "confidence": round(float(confidence), 6),
            "evidence": evidence or {},
        }
        parent = self.nodes[parent_id]
        if child_id not in parent.children:
            parent.children.append(child_id)
        self.edges = [edge for edge in self.edges if edge.child_id != child_id]
        self.edges.append(
            RelationEdge(
                child_id=child_id,
                parent_id=parent_id,
                relation=relation,
                confidence=confidence,
                evidence=evidence or {},
            )
        )
        self.updated_at = time.time()

    def add_secondary_edge(
        self,
        child_id: str,
        parent_id: str,
        relation: str,
        confidence: float,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        self.secondary_edges.append(
            RelationEdge(
                child_id=child_id,
                parent_id=parent_id,
                relation=relation,
                confidence=confidence,
                evidence=evidence or {},
            )
        )
        self.updated_at = time.time()

    def would_create_cycle(self, child_id: str, parent_id: str) -> bool:
        current = parent_id
        visited: set[str] = set()
        while current is not None:
            if current == child_id:
                return True
            if current in visited:
                return True
            visited.add(current)
            node = self.nodes.get(current)
            current = node.parent_id if node is not None else None
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "root_id": self.root_id,
            "map_version": int(self.map_version),
            "obs_watermark": int(self.obs_watermark),
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            "edges": [edge.to_dict() for edge in self.edges],
            "secondary_edges": [edge.to_dict() for edge in self.secondary_edges],
        }
