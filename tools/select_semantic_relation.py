#!/usr/bin/env python3
"""Select a target semantic cluster by a spatial relation to reference clusters.

Example:

    Find the computer closest to a door.

The script does not rely on a pre-built scene graph. It:
1. queries semantic_map.pkl for target candidates,
2. queries semantic_map.pkl for reference candidates,
3. clusters high-scoring points in 3D,
4. applies a geometric relation, and
5. writes JSON + interactive 3D visualization.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import torch
from sklearn.cluster import DBSCAN

from dream.perception.encoders.siglip_encoder import MaskSiglipEncoder


DEFAULT_MAP = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/semantic_map.pkl"
)
DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/visualization/relation_selection"
)
DEFAULT_API_KEY_FILE = "/home/fq/BJHYZJ_FQ/DREAM/.secrets/llm_api_key"
HARDCODED_LLM_API_KEY = ""


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z._-]+", "_", text.strip())
    return slug.strip("_") or "query"


def clean_url(base_url: str) -> str:
    return base_url.rstrip("/")


def read_api_key(env_name: str, key_file: str | None, fallback_key: str = "") -> str | None:
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value.strip()

    if key_file:
        path = Path(key_file).expanduser()
        if path.exists():
            file_value = path.read_text().strip()
            if file_value:
                return file_value

    fallback_key = fallback_key.strip()
    if fallback_key:
        return fallback_key

    return None


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise
        return json.loads(match.group(0))


def as_tensor(value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    else:
        tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def rgb_uint8(value: Any) -> np.ndarray:
    rgb = as_numpy(value)
    if rgb.size == 0:
        return rgb.astype(np.uint8)
    if rgb.max() <= 1.0:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def rgb_css(colors: np.ndarray) -> list[str]:
    colors = rgb_uint8(colors)
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in colors]


def load_map(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing semantic map: {path}")
    with path.open("rb") as f:
        data = pickle.load(f)
    required = ["combined_xyz", "combined_feats", "combined_rgb", "obs_id"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"semantic_map.pkl missing required keys: {missing}")
    return data


def obs_metadata(data: dict[str, Any], obs_id: int) -> dict[str, Any]:
    meta: dict[str, Any] = {"obs_id": int(obs_id)}
    for key in ["image_name", "source_image_id", "source_rgb_path", "source_depth_path"]:
        values = data.get(key)
        if isinstance(values, list) and 0 <= obs_id < len(values):
            meta[key] = values[obs_id]
    return meta


def query_scores(query: str, encoder: MaskSiglipEncoder, features: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        text_feature = encoder.encode_text(query).detach().cpu().float()
    text_feature = torch.nn.functional.normalize(text_feature, p=2, dim=-1)
    return (text_feature @ features.T).reshape(-1)


def build_semantic_clusters(
    *,
    query: str,
    encoder: MaskSiglipEncoder,
    data: dict[str, Any],
    points: torch.Tensor,
    features: torch.Tensor,
    obs_ids: torch.Tensor,
    top_k_points: int,
    cluster_eps: float,
    min_cluster_points: int,
    max_clusters: int,
) -> list[dict[str, Any]]:
    scores = query_scores(query, encoder, features)
    top_k = min(max(top_k_points, 1), scores.numel())
    values, indices = torch.topk(scores, k=top_k, largest=True)

    selected_points = points[indices].numpy().astype(np.float32)
    selected_indices = indices.numpy().astype(np.int64)
    selected_scores = values.numpy().astype(np.float32)
    selected_obs_ids = obs_ids[indices].numpy().astype(np.int64)

    labels = DBSCAN(eps=cluster_eps, min_samples=min_cluster_points).fit_predict(selected_points)
    clusters: list[dict[str, Any]] = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        mask = labels == label
        if int(mask.sum()) < min_cluster_points:
            continue
        pts = selected_points[mask]
        scores_np = selected_scores[mask]
        point_indices = selected_indices[mask]
        cluster_obs_ids = selected_obs_ids[mask]
        best_local = int(np.argmax(scores_np))
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        bbox_extent = bbox_max - bbox_min
        top_source_frames = []
        for obs_id, count in Counter(cluster_obs_ids.tolist()).most_common(8):
            meta = obs_metadata(data, int(obs_id))
            meta["count"] = int(count)
            top_source_frames.append(meta)
        clusters.append(
            {
                "query": query,
                "cluster_id": len(clusters) + 1,
                "label": int(label),
                "num_points": int(mask.sum()),
                "score_max": float(scores_np.max()),
                "score_mean": float(scores_np.mean()),
                "center": pts.mean(axis=0).tolist(),
                "best_point": pts[best_local].tolist(),
                "bbox_min": bbox_min.tolist(),
                "bbox_max": bbox_max.tolist(),
                "bbox_extent": bbox_extent.tolist(),
                "best_point_index": int(point_indices[best_local]),
                "best_point_obs": obs_metadata(data, int(cluster_obs_ids[best_local])),
                "top_source_frames": top_source_frames,
                "_point_indices": point_indices,
                "_points": pts,
            }
        )
    clusters.sort(key=lambda c: (c["score_max"], c["num_points"]), reverse=True)
    clusters = clusters[:max_clusters]
    for i, cluster in enumerate(clusters, start=1):
        cluster["cluster_id"] = i
    return clusters


def distance(a: np.ndarray, b: np.ndarray, mode: str) -> float:
    if mode == "xy":
        return float(np.linalg.norm(a[:2] - b[:2]))
    if mode == "xyz":
        return float(np.linalg.norm(a[:3] - b[:3]))
    raise ValueError(f"Unsupported distance mode: {mode}")


def cluster_confidence_key(cluster: dict[str, Any]) -> tuple[float, int, float]:
    return (
        float(cluster["score_max"]),
        int(cluster["num_points"]),
        float(cluster["score_mean"]),
    )


def rank_reference_clusters(reference_clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(reference_clusters, key=cluster_confidence_key, reverse=True)


def select_relation(
    target_clusters: list[dict[str, Any]],
    reference_clusters: list[dict[str, Any]],
    relation: str,
    distance_mode: str,
    selection_order: str,
    instruction: str = "",
) -> dict[str, Any]:
    if not target_clusters:
        raise RuntimeError("No target clusters available.")
    if not reference_clusters:
        raise RuntimeError("No reference clusters available.")

    reference_ranking = rank_reference_clusters(reference_clusters)
    if selection_order == "llm_free":
        pairs = build_pair_candidates(
            target_clusters,
            reference_clusters,
            distance_mode=distance_mode,
            rank_by_distance=True,
        )
        selection_method = "geometric_llm_free_distance_fallback"
    elif selection_order == "reference_first":
        selected_reference_seed = reference_ranking[0]
        pairs = build_pair_candidates(
            target_clusters,
            [selected_reference_seed],
            distance_mode=distance_mode,
            rank_by_distance=True,
        )
        selection_method = "geometric_reference_first_distance_fallback"
    elif selection_order == "pairwise":
        pairs = build_pair_candidates(
            target_clusters,
            reference_clusters,
            distance_mode=distance_mode,
            rank_by_distance=True,
        )
        selection_method = "geometric_pairwise_distance_fallback"
    else:
        raise ValueError(f"Unsupported selection_order: {selection_order}")

    selected_pair = pairs[0]
    selected_target = next(c for c in target_clusters if c["cluster_id"] == selected_pair["target_cluster_id"])
    selected_reference = next(
        c for c in reference_clusters if c["cluster_id"] == selected_pair["reference_cluster_id"]
    )
    return {
        "selected_target": selected_target,
        "selected_reference": selected_reference,
        "selected_pair": selected_pair,
        "all_pairs_sorted": pairs,
        "reference_cluster_ranking": [clean_cluster(c) for c in reference_ranking],
        "selection_order": selection_order,
        "selection_method": selection_method,
    }


def summarize_cluster_for_llm(cluster: dict[str, Any]) -> dict[str, Any]:
    source_frames = []
    for frame in cluster.get("top_source_frames", [])[:3]:
        source_frames.append(
            {
                "obs_id": frame.get("obs_id"),
                "image_name": frame.get("image_name"),
                "count": frame.get("count"),
            }
        )
    return {
        "cluster_id": cluster["cluster_id"],
        "num_points": cluster["num_points"],
        "score_max": round(float(cluster["score_max"]), 6),
        "score_mean": round(float(cluster["score_mean"]), 6),
        "center_xyz": [round(float(x), 6) for x in cluster["center"]],
        "best_point_xyz": [round(float(x), 6) for x in cluster["best_point"]],
        "bbox_min_xyz": [round(float(x), 6) for x in cluster.get("bbox_min", cluster["center"])],
        "bbox_max_xyz": [round(float(x), 6) for x in cluster.get("bbox_max", cluster["center"])],
        "bbox_extent_xyz": [round(float(x), 6) for x in cluster.get("bbox_extent", [0, 0, 0])],
        "top_source_frames": source_frames,
    }


def build_pair_candidates(
    target_clusters: list[dict[str, Any]],
    reference_clusters: list[dict[str, Any]],
    distance_mode: str,
    rank_by_distance: bool = True,
) -> list[dict[str, Any]]:
    pairs = []
    for target in target_clusters:
        target_center = np.asarray(target["center"], dtype=np.float32)
        for reference in reference_clusters:
            ref_center = np.asarray(reference["center"], dtype=np.float32)
            dist = distance(target_center, ref_center, mode=distance_mode)
            dz = float(target_center[2] - ref_center[2])
            dxy = float(np.linalg.norm(target_center[:2] - ref_center[:2]))
            pairs.append(
                {
                    "pair_id": f"T{target['cluster_id']}_R{reference['cluster_id']}",
                    "target_cluster_id": target["cluster_id"],
                    "reference_cluster_id": reference["cluster_id"],
                    "distance": dist,
                    "xy_distance": dxy,
                    "z_delta_target_minus_reference": dz,
                    "target_center": target["center"],
                    "reference_center": reference["center"],
                }
            )
    if rank_by_distance:
        pairs.sort(key=lambda p: p["distance"])
    else:
        pairs.sort(key=lambda p: (p["target_cluster_id"], p["reference_cluster_id"]))
    return pairs


def llm_select_relation(
    *,
    instruction: str,
    target: str,
    reference: str,
    relation: str,
    distance_mode: str,
    target_clusters: list[dict[str, Any]],
    reference_clusters: list[dict[str, Any]],
    pair_candidates: list[dict[str, Any]],
    selection_order: str,
    api_key: str,
    base_url: str,
    model: str,
    timeout: float,
    max_pairs: int,
) -> dict[str, Any]:
    reference_ranking = rank_reference_clusters(reference_clusters)
    evidence = {
        "instruction": instruction,
        "target_query": target,
        "reference_query": reference,
        "relation_phrase": relation,
        "selection_order": selection_order,
        "selector_policy": (
            "No spatial relation is hardcoded by the Python script. The LLM must infer the "
            "relation semantics from instruction and relation_phrase, then choose one pair "
            "from the provided DREAM candidate clusters."
        ),
        "coordinate_frame_note": (
            "Coordinates are DREAM/COLMAP scene coordinates. The LLM should use numeric "
            "geometry only as evidence; left/right/front/back may be ambiguous without a "
            "known robot or room orientation."
        ),
        "distance_mode": distance_mode,
        "target_clusters": [summarize_cluster_for_llm(c) for c in target_clusters],
        "reference_clusters": [summarize_cluster_for_llm(c) for c in reference_clusters],
        "reference_clusters_ranked_by_confidence": [
            summarize_cluster_for_llm(c) for c in reference_ranking
        ],
        "pair_candidates_with_geometry": pair_candidates[:max_pairs],
    }
    system_prompt = """You are a relation selector for a robot semantic-memory system.

You receive candidate target clusters and reference clusters from DREAM semantic retrieval.
Your job is to choose the best target-reference pair for the user's original instruction.

Important:
- The Python script has not hardcoded the relation semantics for you.
- Read the original instruction and relation_phrase carefully.
- Use the candidate coordinates, bbox extents, semantic scores, point counts, source-frame hints, and pair geometry as evidence.
- Decide which reference cluster and target cluster best satisfy the natural-language relation.
- If several candidates are plausible, choose the best one and explain the ambiguity.
- If the coordinate frame is insufficient for a relation such as left/right/front/back, say so in warnings and choose conservatively.

Return only strict JSON:
{
  "selected_pair_id": "T1_R2",
  "selected_target_cluster_id": 1,
  "selected_reference_cluster_id": 2,
  "confidence": 0.0,
  "reason": "short explanation",
  "warnings": [],
  "needs_visual_verification": true
}
"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        clean_url(base_url) + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM selector HTTP error {exc.code}: {detail}") from exc

    data = json.loads(body)
    content = data["choices"][0]["message"]["content"]
    decision = extract_json_object(content)

    valid_pairs = {p["pair_id"]: p for p in pair_candidates}
    pair_id = str(decision.get("selected_pair_id") or "")
    if pair_id not in valid_pairs:
        target_id = int(decision.get("selected_target_cluster_id"))
        reference_id = int(decision.get("selected_reference_cluster_id"))
        pair_id = f"T{target_id}_R{reference_id}"
    if pair_id not in valid_pairs:
        raise ValueError(f"LLM selected invalid pair: {decision}")

    selected_pair = valid_pairs[pair_id]
    selected_target = next(c for c in target_clusters if c["cluster_id"] == selected_pair["target_cluster_id"])
    selected_reference = next(
        c for c in reference_clusters if c["cluster_id"] == selected_pair["reference_cluster_id"]
    )
    return {
        "selected_target": selected_target,
        "selected_reference": selected_reference,
        "selected_pair": selected_pair,
        "all_pairs_sorted": pair_candidates,
        "reference_cluster_ranking": [clean_cluster(c) for c in reference_ranking],
        "selection_order": selection_order,
        "selection_method": "llm_relation_selector",
        "llm_decision": {
            "selected_pair_id": pair_id,
            "confidence": float(decision.get("confidence", 0.0)),
            "reason": str(decision.get("reason", "")),
            "warnings": decision.get("warnings", []),
            "needs_visual_verification": bool(decision.get("needs_visual_verification", True)),
            "raw": decision,
        },
        "llm_evidence": evidence,
    }


def filter_clusters(
    clusters: list[dict[str, Any]],
    *,
    min_score: float,
    min_points: int,
    role: str,
) -> list[dict[str, Any]]:
    filtered = [
        cluster
        for cluster in clusters
        if float(cluster["score_max"]) >= min_score and int(cluster["num_points"]) >= min_points
    ]
    if not filtered:
        raise RuntimeError(
            f"No {role} clusters remain after filtering "
            f"(min_score={min_score}, min_points={min_points})."
        )
    return filtered


def clean_cluster(cluster: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cluster.items() if not k.startswith("_")}


def sample_indices(num_points: int, max_points: int, keep: np.ndarray) -> np.ndarray:
    all_indices = np.arange(num_points, dtype=np.int64)
    if max_points > 0 and num_points > max_points:
        rng = np.random.default_rng(0)
        sampled = rng.choice(all_indices, size=max_points, replace=False)
    else:
        sampled = all_indices
    return np.unique(np.concatenate([sampled, keep.astype(np.int64)]))


def camera_trace(data: dict[str, Any]) -> go.Scatter3d | None:
    poses = data.get("camera_poses")
    if not isinstance(poses, list) or not poses:
        return None
    centers = []
    for pose in poses:
        arr = as_numpy(pose)
        if arr.shape == (4, 4):
            centers.append(arr[:3, 3])
    if not centers:
        return None
    centers_np = np.asarray(centers, dtype=np.float32)
    return go.Scatter3d(
        x=centers_np[:, 0],
        y=centers_np[:, 1],
        z=centers_np[:, 2],
        mode="lines",
        name="camera trajectory",
        line=dict(color="rgb(40,120,255)", width=5),
        hovertemplate="camera path<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>",
    )


def cluster_trace(clusters: list[dict[str, Any]], name: str, color: str, size: float) -> go.Scatter3d:
    centers = np.asarray([c["center"] for c in clusters], dtype=np.float32)
    text = [
        (
            f"{name} C{c['cluster_id']}<br>"
            f"max={c['score_max']:.4f}<br>"
            f"n={c['num_points']}<br>"
            f"center={[round(float(x), 4) for x in c['center']]}"
        )
        for c in clusters
    ]
    return go.Scatter3d(
        x=centers[:, 0],
        y=centers[:, 1],
        z=centers[:, 2],
        mode="markers+text",
        name=name,
        marker=dict(size=size, color=color, opacity=0.92),
        text=[f"C{c['cluster_id']}" for c in clusters],
        textposition="top center",
        hovertext=text,
        hovertemplate="%{hovertext}<extra></extra>",
    )


def write_visualization(
    *,
    data: dict[str, Any],
    points: np.ndarray,
    colors: np.ndarray,
    target_clusters: list[dict[str, Any]],
    reference_clusters: list[dict[str, Any]],
    selected: dict[str, Any],
    output_dir: Path,
    target: str,
    reference: str,
    relation: str,
    max_background_points: int,
    include_plotlyjs: str | bool,
) -> Path:
    keep = []
    for cluster in target_clusters + reference_clusters:
        keep.extend(cluster["_point_indices"].tolist())
    keep_indices = np.asarray(keep, dtype=np.int64)
    bg_indices = sample_indices(points.shape[0], max_background_points, keep=keep_indices)
    bg_points = points[bg_indices]
    bg_colors = rgb_css(colors[bg_indices])

    selected_target = selected["selected_target"]
    selected_reference = selected["selected_reference"]
    target_center = np.asarray(selected_target["center"], dtype=np.float32)
    reference_center = np.asarray(selected_reference["center"], dtype=np.float32)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=bg_points[:, 0],
            y=bg_points[:, 1],
            z=bg_points[:, 2],
            mode="markers",
            name="semantic map",
            marker=dict(size=1.4, color=bg_colors, opacity=0.42),
            hoverinfo="skip",
        )
    )
    fig.add_trace(cluster_trace(target_clusters, f"{target} candidates", "rgb(255,70,70)", 5.5))
    fig.add_trace(cluster_trace(reference_clusters, f"{reference} candidates", "rgb(50,150,255)", 5.5))
    fig.add_trace(
        go.Scatter3d(
            x=[target_center[0]],
            y=[target_center[1]],
            z=[target_center[2]],
            mode="markers+text",
            name=f"selected {target}",
            marker=dict(size=12, color="rgb(255,220,0)", symbol="diamond"),
            text=[f"SELECTED {target} C{selected_target['cluster_id']}"],
            textposition="top center",
            hovertemplate=(
                f"selected {target}<br>C{selected_target['cluster_id']}<br>"
                "x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[reference_center[0]],
            y=[reference_center[1]],
            z=[reference_center[2]],
            mode="markers+text",
            name=f"matched {reference}",
            marker=dict(size=12, color="rgb(0,255,255)", symbol="diamond"),
            text=[f"MATCHED {reference} C{selected_reference['cluster_id']}"],
            textposition="bottom center",
            hovertemplate=(
                f"matched {reference}<br>C{selected_reference['cluster_id']}<br>"
                "x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[target_center[0], reference_center[0]],
            y=[target_center[1], reference_center[1]],
            z=[target_center[2], reference_center[2]],
            mode="lines",
            name="selected relation distance",
            line=dict(color="rgb(255,255,0)", width=8),
            hoverinfo="skip",
        )
    )
    cam = camera_trace(data)
    if cam is not None:
        fig.add_trace(cam)

    dist = selected["selected_pair"]["distance"]
    fig.update_layout(
        title=(
            f"{target} {relation} {reference}<br>"
            f"<sup>selected {target}=C{selected_target['cluster_id']}, "
            f"{reference}=C{selected_reference['cluster_id']}, distance={dist:.4f}</sup>"
        ),
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, b=0, t=80),
    )
    html_path = output_dir / "relation_selection_3d.html"
    fig.write_html(
        html_path,
        include_plotlyjs=include_plotlyjs,
        full_html=True,
        config={"scrollZoom": True, "displaylogo": False},
    )
    return html_path


def write_index(output_dir: Path, result: dict[str, Any]) -> Path:
    target = result["target"]
    reference = result["reference"]
    selected = result["selection"]
    target_cluster = selected["selected_target"]
    ref_cluster = selected["selected_reference"]
    target_center = [round(float(x), 4) for x in target_cluster["center"]]
    ref_center = [round(float(x), 4) for x in ref_cluster["center"]]
    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Semantic Relation Selection</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;line-height:1.5}}
code{{background:#f5f5f5;padding:2px 4px}}
table{{border-collapse:collapse;width:100%;margin-top:16px}}
th,td{{border:1px solid #ddd;padding:8px;text-align:left}}
th{{background:#f4f4f4}}
</style></head><body>
<h1>Semantic Relation Selection</h1>
<p>Query: <b>{target}</b> {result["relation"]} <b>{reference}</b></p>
<p>Selection method: <code>{selected.get("selection_method", "unknown")}</code></p>
<p>Selection order: <code>{selected.get("selection_order", "unknown")}</code></p>
<p>Selected target: {target} C{target_cluster["cluster_id"]}, center=<code>{target_center}</code></p>
<p>Matched reference: {reference} C{ref_cluster["cluster_id"]}, center=<code>{ref_center}</code></p>
<p>Distance ({result["distance_mode"]}): <code>{selected["selected_pair"]["distance"]:.4f}</code></p>
<p><a href="relation_selection_3d.html">Open interactive 3D visualization</a></p>
"""
    if selected.get("llm_decision"):
        decision = selected["llm_decision"]
        html += f"""
<h2>LLM Decision</h2>
<p>Confidence: <code>{float(decision.get("confidence", 0.0)):.3f}</code></p>
<p>Reason: {decision.get("reason", "")}</p>
<p>Warnings: <code>{json.dumps(decision.get("warnings", []), ensure_ascii=False)}</code></p>
"""
    if selected.get("reference_cluster_ranking"):
        html += f"""
<h2>Reference Confidence Ranking</h2>
<table><tr><th>Rank</th><th>{reference}</th><th>score_max</th><th>num_points</th><th>score_mean</th></tr>
"""
        for i, cluster in enumerate(selected["reference_cluster_ranking"][:20], start=1):
            html += (
                f"<tr><td>{i}</td><td>C{cluster['cluster_id']}</td>"
                f"<td>{float(cluster['score_max']):.4f}</td>"
                f"<td>{int(cluster['num_points'])}</td>"
                f"<td>{float(cluster['score_mean']):.4f}</td></tr>\n"
            )
        html += "</table>\n"
    html += f"""
<h2>Candidate Pair Ranking</h2>
<table><tr><th>Rank</th><th>{target}</th><th>{reference}</th><th>Distance</th></tr>
"""
    for i, pair in enumerate(selected["all_pairs_sorted"][:20], start=1):
        html += (
            f"<tr><td>{i}</td><td>C{pair['target_cluster_id']}</td>"
            f"<td>C{pair['reference_cluster_id']}</td><td>{pair['distance']:.4f}</td></tr>\n"
        )
    html += "</table></body></html>"
    index_path = output_dir / "index.html"
    index_path.write_text(html)
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default=DEFAULT_MAP)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--target", default="computer")
    parser.add_argument("--reference", default="door")
    parser.add_argument("--relation", default="related to")
    parser.add_argument("--distance-mode", default="xy", choices=["xy", "xyz"])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--target-top-k", type=int, default=2000)
    parser.add_argument("--reference-top-k", type=int, default=1600)
    parser.add_argument("--target-eps", type=float, default=0.55)
    parser.add_argument("--reference-eps", type=float, default=0.75)
    parser.add_argument("--min-cluster-points", type=int, default=4)
    parser.add_argument("--target-min-cluster-points", type=int, default=None)
    parser.add_argument("--reference-min-cluster-points", type=int, default=None)
    parser.add_argument("--max-target-clusters", type=int, default=15)
    parser.add_argument("--max-reference-clusters", type=int, default=12)
    parser.add_argument("--min-target-score", type=float, default=0.0)
    parser.add_argument("--min-reference-score", type=float, default=0.0)
    parser.add_argument("--min-target-points", type=int, default=1)
    parser.add_argument("--min-reference-points", type=int, default=1)
    parser.add_argument("--max-background-points", type=int, default=120000)
    parser.add_argument("--plotlyjs", default="inline", choices=["inline", "cdn"])
    parser.add_argument(
        "--selector",
        default="geometry",
        choices=["geometry", "llm"],
        help="geometry uses a simple distance fallback; llm asks an LLM to choose from DREAM candidates.",
    )
    parser.add_argument(
        "--selection-order",
        default="llm_free",
        choices=["llm_free", "reference_first", "pairwise"],
        help=(
            "llm_free gives the LLM all target-reference candidate pairs. reference_first first ranks "
            "reference clusters by semantic confidence. pairwise ranks all pairs geometrically."
        ),
    )
    parser.add_argument("--llm-api-key-env", default="LLM_API_KEY")
    parser.add_argument(
        "--llm-api-key-file",
        default=os.environ.get("LLM_API_KEY_FILE", DEFAULT_API_KEY_FILE),
        help="Local secret file. Env var still takes precedence.",
    )
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "deepseek-chat"))
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    parser.add_argument("--llm-max-pairs", type=int, default=120)
    args = parser.parse_args()

    map_path = Path(args.map).expanduser().resolve()
    base_output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir = base_output_dir / f"{slugify(args.target)}_{args.relation}_{slugify(args.reference)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    include_plotlyjs: str | bool = True if args.plotlyjs == "inline" else "cdn"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[load] semantic map: {map_path}", flush=True)
    data = load_map(map_path)
    points = as_tensor(data["combined_xyz"], dtype=torch.float32)
    features = as_tensor(data["combined_feats"], dtype=torch.float32)
    colors = rgb_uint8(data["combined_rgb"])
    obs_ids = as_tensor(data["obs_id"], dtype=torch.long)
    features = torch.nn.functional.normalize(features, p=2, dim=-1)
    print(
        f"[map] points={points.shape[0]}, feature_dim={features.shape[1]}, observations={len(data.get('rgb', []))}",
        flush=True,
    )

    print(f"[model] loading SigLIP on {device}", flush=True)
    encoder = MaskSiglipEncoder(version="so400m", device=device)

    print(f"[query target] {args.target}", flush=True)
    target_min_cluster_points = (
        args.target_min_cluster_points
        if args.target_min_cluster_points is not None
        else args.min_cluster_points
    )
    reference_min_cluster_points = (
        args.reference_min_cluster_points
        if args.reference_min_cluster_points is not None
        else args.min_cluster_points
    )
    target_clusters = build_semantic_clusters(
        query=args.target,
        encoder=encoder,
        data=data,
        points=points,
        features=features,
        obs_ids=obs_ids,
        top_k_points=args.target_top_k,
        cluster_eps=args.target_eps,
        min_cluster_points=target_min_cluster_points,
        max_clusters=args.max_target_clusters,
    )
    print(f"  target clusters={len(target_clusters)}", flush=True)
    target_clusters_for_selection = filter_clusters(
        target_clusters,
        min_score=args.min_target_score,
        min_points=args.min_target_points,
        role="target",
    )
    if len(target_clusters_for_selection) != len(target_clusters):
        print(
            f"  target clusters after filter={len(target_clusters_for_selection)} "
            f"(min_score={args.min_target_score}, min_points={args.min_target_points})",
            flush=True,
        )

    print(f"[query reference] {args.reference}", flush=True)
    reference_clusters = build_semantic_clusters(
        query=args.reference,
        encoder=encoder,
        data=data,
        points=points,
        features=features,
        obs_ids=obs_ids,
        top_k_points=args.reference_top_k,
        cluster_eps=args.reference_eps,
        min_cluster_points=reference_min_cluster_points,
        max_clusters=args.max_reference_clusters,
    )
    print(f"  reference clusters={len(reference_clusters)}", flush=True)
    reference_clusters_for_selection = filter_clusters(
        reference_clusters,
        min_score=args.min_reference_score,
        min_points=args.min_reference_points,
        role="reference",
    )
    if len(reference_clusters_for_selection) != len(reference_clusters):
        print(
            f"  reference clusters after filter={len(reference_clusters_for_selection)} "
            f"(min_score={args.min_reference_score}, min_points={args.min_reference_points})",
            flush=True,
        )

    fallback_selected = select_relation(
        target_clusters=target_clusters_for_selection,
        reference_clusters=reference_clusters_for_selection,
        relation=args.relation,
        distance_mode=args.distance_mode,
        selection_order=args.selection_order,
        instruction=args.instruction,
    )
    pair_candidates = (
        build_pair_candidates(
            target_clusters_for_selection,
            reference_clusters_for_selection,
            distance_mode=args.distance_mode,
            rank_by_distance=False,
        )
        if args.selector == "llm" and args.selection_order == "llm_free"
        else fallback_selected["all_pairs_sorted"]
    )
    selected = fallback_selected
    if args.selector == "llm":
        api_key = read_api_key(
            args.llm_api_key_env,
            args.llm_api_key_file,
            fallback_key=HARDCODED_LLM_API_KEY,
        )
        if not api_key:
            raise RuntimeError(
                f"Missing API key. Set {args.llm_api_key_env} or put the key in "
                f"{args.llm_api_key_file}, or fill HARDCODED_LLM_API_KEY for private local testing."
            )
        try:
            selected = llm_select_relation(
                instruction=args.instruction or f"Find {args.target} {args.relation} {args.reference}",
                target=args.target,
                reference=args.reference,
                relation=args.relation,
                distance_mode=args.distance_mode,
                target_clusters=target_clusters_for_selection,
                reference_clusters=reference_clusters_for_selection,
                pair_candidates=pair_candidates,
                selection_order=args.selection_order,
                api_key=api_key,
                base_url=args.llm_base_url,
                model=args.llm_model,
                timeout=args.llm_timeout,
                max_pairs=args.llm_max_pairs,
            )
        except Exception as exc:
            selected = fallback_selected
            selected["selection_method"] = f"geometric_{args.selection_order}_fallback_after_llm_error"
            selected["llm_error"] = repr(exc)
            print(f"[warn] LLM selector failed, using geometric fallback: {exc}", flush=True)

    html_path = write_visualization(
        data=data,
        points=points.numpy(),
        colors=colors,
        target_clusters=target_clusters,
        reference_clusters=reference_clusters,
        selected=selected,
        output_dir=output_dir,
        target=args.target,
        reference=args.reference,
        relation=args.relation,
        max_background_points=args.max_background_points,
        include_plotlyjs=include_plotlyjs,
    )

    result = {
        "map": str(map_path),
        "instruction": args.instruction,
        "target": args.target,
        "reference": args.reference,
        "relation": args.relation,
        "distance_mode": args.distance_mode,
        "parameters": {
            "target_top_k": args.target_top_k,
            "reference_top_k": args.reference_top_k,
            "target_eps": args.target_eps,
            "reference_eps": args.reference_eps,
            "min_cluster_points": args.min_cluster_points,
            "target_min_cluster_points": target_min_cluster_points,
            "reference_min_cluster_points": reference_min_cluster_points,
            "max_target_clusters": args.max_target_clusters,
            "max_reference_clusters": args.max_reference_clusters,
            "min_target_score": args.min_target_score,
            "min_reference_score": args.min_reference_score,
            "min_target_points": args.min_target_points,
            "min_reference_points": args.min_reference_points,
            "selector": args.selector,
            "selection_order": args.selection_order,
            "llm_base_url": args.llm_base_url if args.selector == "llm" else None,
            "llm_model": args.llm_model if args.selector == "llm" else None,
        },
        "target_clusters": [clean_cluster(c) for c in target_clusters],
        "reference_clusters": [clean_cluster(c) for c in reference_clusters],
        "target_clusters_used_for_selection": [clean_cluster(c) for c in target_clusters_for_selection],
        "reference_clusters_used_for_selection": [clean_cluster(c) for c in reference_clusters_for_selection],
        "selection": {
            "selected_target": clean_cluster(selected["selected_target"]),
            "selected_reference": clean_cluster(selected["selected_reference"]),
            "selected_pair": selected["selected_pair"],
            "all_pairs_sorted": selected["all_pairs_sorted"],
            "reference_cluster_ranking": selected.get("reference_cluster_ranking"),
            "selection_order": selected.get("selection_order"),
            "selection_method": selected.get("selection_method", "unknown"),
            "llm_decision": selected.get("llm_decision"),
            "llm_error": selected.get("llm_error"),
        },
        "llm_evidence": selected.get("llm_evidence"),
        "outputs": {
            "output_dir": str(output_dir),
            "interactive_3d_html": str(html_path),
            "result_json": str(output_dir / "relation_selection_result.json"),
        },
        "note": (
            "The selected target is chosen from DREAM semantic candidate clusters. "
            "With --selector llm, the LLM chooses from candidate clusters using relation text and geometry. "
            "Clusters are semantic candidates, not guaranteed object instances."
        ),
    }
    result_path = output_dir / "relation_selection_result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    index_path = write_index(output_dir, result)

    target = selected["selected_target"]
    reference = selected["selected_reference"]
    pair = selected["selected_pair"]
    print("[selection]", flush=True)
    print(f"  method={selected.get('selection_method', 'unknown')}", flush=True)
    if selected.get("llm_decision"):
        print(
            "  llm confidence={:.3f} reason={}".format(
                float(selected["llm_decision"].get("confidence", 0.0)),
                selected["llm_decision"].get("reason", ""),
            ),
            flush=True,
        )
    if selected.get("llm_error"):
        print(f"  llm_error={selected['llm_error']}", flush=True)
    print(
        "  selected {} C{} center={} best={} score={:.4f}".format(
            args.target,
            target["cluster_id"],
            [round(float(x), 4) for x in target["center"]],
            [round(float(x), 4) for x in target["best_point"]],
            target["score_max"],
        ),
        flush=True,
    )
    print(
        "  matched {} C{} center={} best={} score={:.4f}".format(
            args.reference,
            reference["cluster_id"],
            [round(float(x), 4) for x in reference["center"]],
            [round(float(x), 4) for x in reference["best_point"]],
            reference["score_max"],
        ),
        flush=True,
    )
    print(f"  distance_{args.distance_mode}={pair['distance']:.4f}", flush=True)
    print(f"[done] result={result_path}", flush=True)
    print(f"[done] index={index_path}", flush=True)
    print(f"[done] html={html_path}", flush=True)


if __name__ == "__main__":
    main()
