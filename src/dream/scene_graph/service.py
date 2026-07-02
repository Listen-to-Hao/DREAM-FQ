from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch

from dream.scene_graph.graph_store import (
    save_build_summary,
    save_scene_graph,
    save_scene_objects,
    write_json,
)
from dream.scene_graph.floor_alignment import (
    FloorAlignmentConfig,
    align_semantic_map_to_floor,
)
from dream.scene_graph.instance_extractor import (
    ObjectExtractionConfig,
    extract_scene_objects,
    load_semantic_map,
)
from dream.scene_graph.object_verifier import (
    MllmVerificationConfig,
    ObjectVerificationConfig,
    verify_scene_objects_with_mllm,
    verify_scene_objects_with_owl,
)
from dream.scene_graph.relation_rules import (
    RelationRuleConfig,
    build_scene_graph,
    graph_relation_counts,
)
from dream.scene_graph.visualization import write_visualizations


def build_scene_graph_from_semantic_map(
    *,
    map_path: str | Path,
    output_dir: str | Path,
    class_names: list[str],
    part_class_names: set[str],
    extraction_config: ObjectExtractionConfig | None = None,
    floor_alignment_config: FloorAlignmentConfig | None = None,
    verification_config: ObjectVerificationConfig | None = None,
    mllm_verification_config: MllmVerificationConfig | None = None,
    relation_config: RelationRuleConfig | None = None,
    encoder_version: str = "so400m",
    device: str | None = None,
    render_png: bool = True,
    write_debug_ply: bool = True,
    max_ply_points: int = 200000,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    extraction_config = extraction_config or ObjectExtractionConfig()
    floor_alignment_config = floor_alignment_config or FloorAlignmentConfig()
    verification_config = verification_config or ObjectVerificationConfig()
    mllm_verification_config = mllm_verification_config or MllmVerificationConfig()
    relation_config = relation_config or RelationRuleConfig()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    map_path = Path(map_path).expanduser().resolve()
    log(f"[load] semantic map: {map_path}")
    semantic_map = load_semantic_map(map_path)
    point_count = int(semantic_map["combined_xyz"].shape[0])
    feature_dim = int(semantic_map["combined_feats"].shape[1])
    log(f"[map] points={point_count}, feature_dim={feature_dim}, classes={len(class_names)}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[model] loading SigLIP {encoder_version} on {device}")
    from dream.perception.encoders.siglip_encoder import MaskSiglipEncoder

    encoder = MaskSiglipEncoder(version=encoder_version, device=device)

    floor_alignment_report: dict[str, Any] = {"enabled": False}
    if floor_alignment_config.enabled:
        semantic_map, floor_alignment_report = align_semantic_map_to_floor(
            semantic_map=semantic_map,
            encoder=encoder,
            config=floor_alignment_config,
            progress=log,
        )
        if floor_alignment_report.get("enabled") and relation_config.floor_height is None:
            relation_config.floor_height = 0.0

    objects = extract_scene_objects(
        semantic_map=semantic_map,
        class_names=class_names,
        part_class_names=part_class_names,
        encoder=encoder,
        config=extraction_config,
        progress=log,
    )
    log(f"[objects] extracted={len(objects)}")
    extracted_objects = list(objects)

    verification_report: list[dict[str, Any]] = []
    if verification_config.enabled:
        objects, verification_report = verify_scene_objects_with_owl(
            semantic_map=semantic_map,
            objects=objects,
            config=verification_config,
            device=device,
            progress=log,
        )
        log(f"[objects] after verification={len(objects)}")

    mllm_verification_report: list[dict[str, Any]] = []
    if mllm_verification_config.enabled:
        if mllm_verification_config.input_scope == "all_extracted":
            mllm_input_objects = extracted_objects
        elif mllm_verification_config.input_scope == "owl_kept":
            mllm_input_objects = objects
        else:
            raise ValueError(
                "Unsupported mLLM input scope: "
                f"{mllm_verification_config.input_scope}"
            )
        objects, mllm_verification_report = verify_scene_objects_with_mllm(
            semantic_map=semantic_map,
            objects=mllm_input_objects,
            config=mllm_verification_config,
            output_dir=output,
            progress=log,
        )
        log(f"[objects] after mLLM verification={len(objects)}")

    graph = build_scene_graph(
        objects,
        relation_config,
        graph_id=f"dream_scene_graph::{map_path.name}",
    )
    relation_counts = graph_relation_counts(graph)
    log(f"[graph] nodes={len(graph.nodes)}, edges={len(graph.edges)}, relations={relation_counts}")

    paths: dict[str, Any] = {}
    if floor_alignment_config.enabled:
        paths["floor_alignment_json"] = str(
            write_json(output / "floor_alignment.json", floor_alignment_report)
        )
    paths.update(save_scene_objects(output, objects))
    if verification_config.enabled:
        paths["object_verification_json"] = str(
            write_json(
                output / "object_verification.json",
                {
                    "enabled": True,
                    "method": verification_config.method,
                    "kept_count": len(objects),
                    "checked_count": len(verification_report),
                    "reports": verification_report,
                },
            )
        )
    if mllm_verification_config.enabled:
        paths["mllm_object_verification_json"] = str(
            write_json(
                output / "mllm_object_verification.json",
                {
                    "enabled": True,
                    "provider": mllm_verification_config.provider,
                    "model": mllm_verification_config.model,
                    "input_scope": mllm_verification_config.input_scope,
                    "kept_count": len(objects),
                    "checked_count": len(mllm_verification_report),
                    "reports": mllm_verification_report,
                },
            )
        )
    paths.update(save_scene_graph(output, graph))
    paths.update(
        write_visualizations(
            output,
            graph,
            objects,
            render_png=render_png,
            write_ply=write_debug_ply,
            max_ply_points=max_ply_points,
        )
    )

    mllm_config_summary = asdict(mllm_verification_config)
    if mllm_config_summary.get("api_key"):
        mllm_config_summary["api_key"] = "<set>"

    summary = {
        "map_path": str(map_path),
        "output_dir": str(output),
        "point_count": point_count,
        "feature_dim": feature_dim,
        "class_names": class_names,
        "part_class_names": sorted(part_class_names),
        "object_count": len(objects),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "relation_counts": relation_counts,
        "extraction_config": asdict(extraction_config),
        "floor_alignment_config": asdict(floor_alignment_config),
        "floor_alignment_report": floor_alignment_report,
        "verification_config": asdict(verification_config),
        "mllm_verification_config": mllm_config_summary,
        "relation_config": asdict(relation_config),
        "paths": paths,
    }
    paths["build_summary_json"] = save_build_summary(output, summary)
    summary["paths"] = paths
    log(f"[done] output: {output}")
    return {
        "objects": objects,
        "graph": graph,
        "summary": summary,
        "paths": paths,
    }
