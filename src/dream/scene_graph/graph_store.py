from __future__ import annotations

import json
import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dream.scene_graph.schema import DreamSceneGraph, DreamSceneObject


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(jsonable(v) for v in value)
    return value


def write_json(path: str | Path, data: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(jsonable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def write_pickle(path: str | Path, data: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(data, f)
    return output_path


def save_scene_objects(output_dir: str | Path, objects: list[DreamSceneObject]) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "scene_objects_pkl": str(write_pickle(output / "scene_objects.pkl", objects)),
        "scene_objects_json": str(
            write_json(
                output / "scene_objects.json",
                {
                    "object_count": len(objects),
                    "objects": [obj.to_dict(include_points=False) for obj in objects],
                },
            )
        ),
    }
    return paths


def save_scene_graph(output_dir: str | Path, graph: DreamSceneGraph) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "scene_graph_pkl": str(write_pickle(output / "scene_graph.pkl", graph)),
        "scene_graph_json": str(write_json(output / "scene_graph.json", graph.to_dict())),
    }
    return paths


def save_build_summary(output_dir: str | Path, summary: dict[str, Any]) -> str:
    return str(write_json(Path(output_dir) / "build_summary.json", summary))
