#!/usr/bin/env python3
"""Project semantic text-query candidates from semantic_map.pkl back onto RGB frames.

This is meant for visual QA:

1. Query the saved DREAM semantic memory with text.
2. Select many high-scoring points, not only the single best point.
3. Cluster them in 3D as candidate object regions.
4. Project the clusters onto stored RGB observations and draw labels/boxes.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import DBSCAN

from dream.perception.encoders.siglip_encoder import MaskSiglipEncoder


DEFAULT_MAP = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/semantic_map.pkl"
)
DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/visualization/semantic_2d_annotations"
)

PALETTE = [
    (255, 60, 60),
    (40, 140, 255),
    (50, 210, 90),
    (255, 180, 30),
    (190, 90, 255),
    (0, 210, 210),
    (255, 90, 180),
    (130, 210, 40),
    (255, 120, 40),
    (80, 80, 255),
]


def parse_queries(raw: str | None) -> list[str]:
    if raw:
        return [q.strip() for q in raw.split(",") if q.strip()]
    typed = input("请输入要在 2D 图片上标注的物体名称，例如 computer/chair/table: ").strip()
    return [typed] if typed else []


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z._-]+", "_", text.strip())
    return slug.strip("_") or "query"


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
    if rgb.max() <= 1.0:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def load_map(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing semantic map: {path}")
    with path.open("rb") as f:
        data = pickle.load(f)
    required = ["combined_xyz", "combined_feats", "combined_rgb", "obs_id", "camera_poses", "camera_K", "rgb"]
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


def parse_frame_selector(raw: str | None, data: dict[str, Any]) -> list[int]:
    if not raw:
        return []
    image_names = data.get("image_name", [])
    name_to_obs = {name: i for i, name in enumerate(image_names)} if isinstance(image_names, list) else {}
    selected = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        if item.isdigit():
            selected.append(int(item))
        elif item in name_to_obs:
            selected.append(int(name_to_obs[item]))
        else:
            raise ValueError(f"Unknown frame selector: {item}. Use obs_id or image_name.")
    return selected


def project_world_points(points_world: np.ndarray, camera_pose: np.ndarray, camera_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(points_world) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=bool)
    ones = np.ones((points_world.shape[0], 1), dtype=np.float32)
    points_h = np.concatenate([points_world.astype(np.float32), ones], axis=1)
    world_to_camera = np.linalg.inv(camera_pose.astype(np.float32))
    points_cam = (world_to_camera @ points_h.T).T[:, :3]
    z = points_cam[:, 2]
    valid = z > 1e-6
    uv = np.zeros((points_world.shape[0], 2), dtype=np.float32)
    uv[:, 0] = camera_k[0, 0] * (points_cam[:, 0] / z) + camera_k[0, 2]
    uv[:, 1] = camera_k[1, 1] * (points_cam[:, 1] / z) + camera_k[1, 2]
    return uv, valid


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    x, y = xy
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(255, 255, 255),
        outline=color,
        width=2,
    )
    draw.text((x, y), text, fill=(0, 0, 0), font=font)


def add_banner(image: Image.Image, text: str) -> Image.Image:
    banner_h = 54
    out = Image.new("RGB", (image.width, image.height + banner_h), "white")
    out.paste(image, (0, banner_h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), text, fill=(0, 0, 0))
    return out


def query_scores(
    query: str,
    encoder: MaskSiglipEncoder,
    features: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        text_feature = encoder.encode_text(query).detach().cpu().float()
    text_feature = torch.nn.functional.normalize(text_feature, p=2, dim=-1)
    return (text_feature @ features.T).reshape(-1)


def build_clusters(
    selected_points: np.ndarray,
    selected_indices: np.ndarray,
    selected_scores: np.ndarray,
    selected_obs_ids: np.ndarray,
    eps: float,
    min_samples: int,
    max_clusters: int,
) -> list[dict[str, Any]]:
    if len(selected_points) == 0:
        return []
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(selected_points)
    clusters = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        mask = labels == label
        if int(mask.sum()) < min_samples:
            continue
        pts = selected_points[mask]
        scores = selected_scores[mask]
        indices = selected_indices[mask]
        obs_ids = selected_obs_ids[mask]
        best_local = int(np.argmax(scores))
        clusters.append(
            {
                "cluster_id": len(clusters) + 1,
                "label": int(label),
                "num_points": int(mask.sum()),
                "score_max": float(scores.max()),
                "score_mean": float(scores.mean()),
                "center": pts.mean(axis=0).tolist(),
                "best_point": pts[best_local].tolist(),
                "best_point_index": int(indices[best_local]),
                "top_source_obs_ids": [
                    {"obs_id": int(obs), "count": int(count)}
                    for obs, count in Counter(obs_ids.tolist()).most_common(8)
                ],
                "_indices": indices,
                "_points": pts,
                "_scores": scores,
            }
        )
    clusters.sort(key=lambda x: (x["score_max"], x["num_points"]), reverse=True)
    clusters = clusters[:max_clusters]
    for i, cluster in enumerate(clusters, start=1):
        cluster["cluster_id"] = i
    return clusters


def auto_select_frames(clusters: list[dict[str, Any]], data: dict[str, Any], num_frames: int) -> list[int]:
    counts: Counter[int] = Counter()
    for cluster in clusters:
        for item in cluster["top_source_obs_ids"]:
            counts[int(item["obs_id"])] += int(item["count"])
    selected = [obs for obs, _ in counts.most_common(num_frames)]
    max_obs = len(data.get("rgb", []))
    return [obs for obs in selected if 0 <= obs < max_obs]


def frame_image(data: dict[str, Any], obs_id: int) -> Image.Image:
    arr = rgb_uint8(data["rgb"][obs_id])
    return Image.fromarray(arr).convert("RGB")


def annotate_frame(
    data: dict[str, Any],
    query: str,
    clusters: list[dict[str, Any]],
    obs_id: int,
    output_path: Path,
    min_visible_points: int,
) -> dict[str, Any]:
    image = frame_image(data, obs_id)
    draw = ImageDraw.Draw(image)
    camera_pose = as_numpy(data["camera_poses"][obs_id]).astype(np.float32)
    camera_k = as_numpy(data["camera_K"][obs_id]).astype(np.float32)
    image_name = data.get("image_name", [None] * (obs_id + 1))[obs_id]

    visible_clusters = []
    for ci, cluster in enumerate(clusters):
        color = PALETTE[ci % len(PALETTE)]
        points = np.asarray(cluster["_points"], dtype=np.float32)
        uv, front = project_world_points(points, camera_pose, camera_k)
        inside = (
            front
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < image.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < image.height)
        )
        visible_uv = uv[inside]
        if len(visible_uv) < min_visible_points:
            continue

        xs = visible_uv[:, 0]
        ys = visible_uv[:, 1]
        x0, y0 = int(max(0, xs.min() - 6)), int(max(0, ys.min() - 6))
        x1, y1 = int(min(image.width - 1, xs.max() + 6)), int(min(image.height - 1, ys.max() + 6))
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        for u, v in visible_uv[:160]:
            r = 3
            draw.ellipse((u - r, v - r, u + r, v + r), fill=color, outline=(0, 0, 0))

        text = (
            f"{query} C{cluster['cluster_id']} "
            f"max={cluster['score_max']:.3f} n={cluster['num_points']}"
        )
        draw_label(draw, (x0 + 3, max(2, y0 - 18)), text, color)
        visible_clusters.append(
            {
                "cluster_id": cluster["cluster_id"],
                "visible_points": int(len(visible_uv)),
                "bbox_xyxy": [x0, y0, x1, y1],
                "score_max": cluster["score_max"],
                "center": cluster["center"],
            }
        )

    banner = (
        f"query={query} | obs_id={obs_id} | image={image_name} | "
        f"visible clusters={len(visible_clusters)}/{len(clusters)}"
    )
    annotated = add_banner(image, banner)
    annotated.save(output_path)
    return {
        "obs_id": int(obs_id),
        "image_name": image_name,
        "output_path": str(output_path),
        "visible_clusters": visible_clusters,
    }


def clean_cluster_for_json(cluster: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in cluster.items() if not k.startswith("_")}
    source = []
    for item in out["top_source_obs_ids"]:
        meta = obs_metadata(data, int(item["obs_id"]))
        meta["count"] = item["count"]
        source.append(meta)
    out["top_source_frames"] = source
    del out["top_source_obs_ids"]
    return out


def write_index(query_dir: Path, query: str, summary: dict[str, Any]) -> None:
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'>",
        f"<title>2D Semantic Annotation: {query}</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;line-height:1.5}"
        "img{max-width:100%;border:1px solid #ddd;margin:8px 0 24px}"
        "code{background:#f5f5f5;padding:2px 4px}</style>",
        "</head><body>",
        f"<h1>2D Semantic Annotation: {query}</h1>",
        f"<p>Selected clusters: {len(summary['clusters'])}; annotated frames: {len(summary['annotated_frames'])}</p>",
        "<h2>Clusters</h2><ul>",
    ]
    for cluster in summary["clusters"]:
        lines.append(
            "<li>"
            f"C{cluster['cluster_id']}: max={cluster['score_max']:.4f}, "
            f"mean={cluster['score_mean']:.4f}, n={cluster['num_points']}, "
            f"center=<code>{[round(float(x), 4) for x in cluster['center']]}</code>"
            "</li>"
        )
    lines.append("</ul><h2>Annotated Frames</h2>")
    for frame in summary["annotated_frames"]:
        rel = Path(frame["output_path"]).relative_to(query_dir)
        lines.append(f"<h3>obs_id={frame['obs_id']} image={frame['image_name']}</h3>")
        lines.append(f"<img src='{rel}'>")
    lines.append("</body></html>")
    (query_dir / "index.html").write_text("\n".join(lines))


def process_query(
    query: str,
    encoder: MaskSiglipEncoder,
    data: dict[str, Any],
    points: torch.Tensor,
    features: torch.Tensor,
    obs_ids: torch.Tensor,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scores = query_scores(query, encoder, features)
    top_k = min(max(args.top_k_points, 1), scores.numel())
    values, indices = torch.topk(scores, k=top_k, largest=True)

    selected_indices = indices.numpy().astype(np.int64)
    selected_points = points[indices].numpy().astype(np.float32)
    selected_scores = values.numpy().astype(np.float32)
    selected_obs_ids = obs_ids[indices].numpy().astype(np.int64)

    clusters = build_clusters(
        selected_points=selected_points,
        selected_indices=selected_indices,
        selected_scores=selected_scores,
        selected_obs_ids=selected_obs_ids,
        eps=args.cluster_eps,
        min_samples=args.min_cluster_points,
        max_clusters=args.max_clusters,
    )
    if not clusters:
        raise RuntimeError(
            f"No clusters found for query={query}. Try larger --top-k-points or larger --cluster-eps."
        )

    query_dir = output_dir / slugify(query)
    query_dir.mkdir(parents=True, exist_ok=True)
    selected_frames = parse_frame_selector(args.frames, data)
    if not selected_frames:
        selected_frames = auto_select_frames(clusters, data, num_frames=args.num_frames)

    annotated_frames = []
    for obs_id in selected_frames:
        output_path = query_dir / f"annotated_obs_{obs_id:04d}.png"
        annotated_frames.append(
            annotate_frame(
                data=data,
                query=query,
                clusters=clusters,
                obs_id=obs_id,
                output_path=output_path,
                min_visible_points=args.min_visible_points,
            )
        )

    json_clusters = [clean_cluster_for_json(cluster, data) for cluster in clusters]
    summary = {
        "query": query,
        "top_k_points": int(top_k),
        "cluster_eps": args.cluster_eps,
        "min_cluster_points": args.min_cluster_points,
        "clusters": json_clusters,
        "annotated_frames": annotated_frames,
        "note": (
            "Clusters are high-scoring semantic candidate regions, not guaranteed instance masks. "
            "If multiple similar objects are visible in the top candidates, they are listed as separate clusters."
        ),
    }
    result_path = query_dir / "semantic_2d_annotation_result.json"
    result_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    write_index(query_dir, query, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default=DEFAULT_MAP)
    parser.add_argument("--query", default=None, help="Comma-separated text queries. If omitted, prompts interactively.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k-points", type=int, default=800)
    parser.add_argument("--cluster-eps", type=float, default=0.55)
    parser.add_argument("--min-cluster-points", type=int, default=4)
    parser.add_argument("--max-clusters", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=6)
    parser.add_argument("--frames", default=None, help="Optional comma-separated obs_id or image_name list, e.g. 463,513 or 0498.jpg.")
    parser.add_argument("--min-visible-points", type=int, default=2)
    args = parser.parse_args()

    queries = parse_queries(args.query)
    if not queries:
        raise ValueError("No query text was provided")

    map_path = Path(args.map).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[load] semantic map: {map_path}", flush=True)
    data = load_map(map_path)
    points = as_tensor(data["combined_xyz"], dtype=torch.float32)
    features = as_tensor(data["combined_feats"], dtype=torch.float32)
    obs_ids = as_tensor(data["obs_id"], dtype=torch.long)
    features = torch.nn.functional.normalize(features, p=2, dim=-1)
    print(
        f"[map] points={points.shape[0]}, feature_dim={features.shape[1]}, observations={len(data.get('rgb', []))}",
        flush=True,
    )

    print(f"[model] loading SigLIP on {device}", flush=True)
    encoder = MaskSiglipEncoder(version="so400m", device=device)

    all_summaries = []
    for query in queries:
        print(f"[query] {query}", flush=True)
        summary = process_query(query, encoder, data, points, features, obs_ids, output_dir, args)
        all_summaries.append(summary)
        print(
            f"  clusters={len(summary['clusters'])}, annotated_frames={len(summary['annotated_frames'])}",
            flush=True,
        )
        for cluster in summary["clusters"][:5]:
            print(
                "  C{} max={:.4f} n={} center={}".format(
                    cluster["cluster_id"],
                    cluster["score_max"],
                    cluster["num_points"],
                    [round(float(x), 4) for x in cluster["center"]],
                ),
                flush=True,
            )

    run_summary = {
        "map": str(map_path),
        "output_dir": str(output_dir),
        "queries": queries,
        "results": all_summaries,
    }
    summary_path = output_dir / "semantic_2d_annotation_summary.json"
    summary_path.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2))
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
