from __future__ import annotations

import json
import re
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, ImageDraw

from dream.scene_graph.instance_extractor import canonical_class_name, to_numpy
from dream.scene_graph.schema import DreamSceneObject


@dataclass
class ObjectVerificationConfig:
    enabled: bool = False
    method: str = "owl"
    owl_version: str = "owlv2-L-p14-ensemble"
    confidence_threshold: float = 0.08
    max_frames_per_object: int = 3
    min_verified_detections: int = 1
    bbox_margin: float = 0.35
    max_center_distance: float = 0.85
    max_depth: float = 3.0
    keep_unverified: bool = False
    verify_part_objects: bool = True


@dataclass
class MllmVerificationConfig:
    enabled: bool = False
    provider: str = "deepseek"
    model: str | None = "deepseek-v4-pro"
    api_key: str | None = None
    base_url: str | None = None
    input_scope: str = "owl_kept"
    max_objects: int = 0
    max_frames_per_object: int = 2
    min_positive_votes: int = 1
    confidence_threshold: float = 0.5
    keep_unverified: bool = True
    verify_part_objects: bool = True
    max_depth: float = 0.0
    min_projected_points: int = 8
    crop_padding: int = 48
    min_crop_size: int = 64
    max_image_side: int = 900
    timeout_sec: int = 60
    save_debug_images: bool = True
    debug_image_subdir: str = "mllm_debug_images"


SCENE_GRAPH_MLLM_VERIFY_PROMPT = """
You are verifying object candidates for a 3D scene graph.

You will receive one image. The red rectangle marks one candidate object region.
Only judge the object inside the red rectangle. Ignore other similar objects outside it.

Respond with exactly one JSON object:
{
  "answer": true or false,
  "confidence": a number from 0 to 1,
  "caption": "one short sentence explaining the decision"
}
"""


def _bbox_distance_to_point(obj: DreamSceneObject, point: np.ndarray, margin: float) -> float:
    bbox_min = obj.bbox_min - margin
    bbox_max = obj.bbox_max + margin
    delta = np.maximum(np.maximum(bbox_min - point, point - bbox_max), 0.0)
    return float(np.linalg.norm(delta))


def _point_matches_object(
    obj: DreamSceneObject,
    point: np.ndarray,
    bbox_margin: float,
    max_center_distance: float,
) -> tuple[bool, dict[str, Any]]:
    point = np.asarray(point, dtype=np.float32).reshape(3)
    bbox_distance = _bbox_distance_to_point(obj, point, bbox_margin)
    center_distance = float(np.linalg.norm(point - obj.center))
    bbox_diag = float(np.linalg.norm(obj.bbox_max - obj.bbox_min))
    adaptive_center_distance = max(max_center_distance, 0.75 * bbox_diag)
    matched = bbox_distance <= 1e-6 or center_distance <= adaptive_center_distance
    return matched, {
        "point": [round(float(x), 6) for x in point.tolist()],
        "bbox_distance": round(float(bbox_distance), 6),
        "center_distance": round(float(center_distance), 6),
        "adaptive_center_distance": round(float(adaptive_center_distance), 6),
        "bbox_margin": round(float(bbox_margin), 6),
    }


def _frame_index_for_obs_id(semantic_map: dict[str, Any], obs_id: int) -> int | None:
    rgb_frames = semantic_map.get("rgb") or []
    num_frames = len(rgb_frames)
    if 0 <= obs_id < num_frames:
        return int(obs_id)
    if 0 <= obs_id - 1 < num_frames:
        return int(obs_id - 1)
    return None


def _frame_data(semantic_map: dict[str, Any], frame_index: int) -> tuple[Any, Any, Any, Any]:
    return (
        semantic_map["rgb"][frame_index],
        semantic_map["depth"][frame_index],
        semantic_map["camera_K"][frame_index],
        semantic_map["camera_poses"][frame_index],
    )


def _rgb_to_uint8(rgb: Any) -> np.ndarray:
    arr = to_numpy(rgb)
    if arr.ndim == 4:
        arr = arr.squeeze()
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.max(initial=0) <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _project_object_bbox(
    *,
    obj: DreamSceneObject,
    semantic_map: dict[str, Any],
    frame_index: int,
    config: MllmVerificationConfig,
) -> dict[str, Any] | None:
    rgb, _depth, camera_k, camera_pose = _frame_data(semantic_map, frame_index)
    rgb_np = _rgb_to_uint8(rgb)
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
        return None

    height, width = rgb_np.shape[:2]
    points = np.asarray(obj.points, dtype=np.float32).reshape((-1, 3))
    if points.size == 0:
        return None
    if points.shape[0] > 6000:
        step = max(points.shape[0] // 6000, 1)
        points = points[::step]

    k = to_numpy(camera_k, np.float32).reshape((3, 3))
    pose = to_numpy(camera_pose, np.float32).reshape((4, 4))
    inv_pose = np.linalg.inv(pose)
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    points_h = np.concatenate([points, ones], axis=1)
    camera_points = (inv_pose @ points_h.T).T[:, :3]
    z = camera_points[:, 2]
    valid = z > 1e-4
    if config.max_depth > 0:
        valid &= z <= float(config.max_depth)
    if not np.any(valid):
        return None

    camera_points = camera_points[valid]
    z = z[valid]
    projected = (k @ camera_points.T).T
    xy = projected[:, :2] / z.reshape((-1, 1))
    inside = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < width)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < height)
        & np.isfinite(xy).all(axis=1)
    )
    xy = xy[inside]
    if xy.shape[0] < config.min_projected_points:
        return None

    x1, y1 = np.floor(xy.min(axis=0)).astype(int).tolist()
    x2, y2 = np.ceil(xy.max(axis=0)).astype(int).tolist()
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    return {
        "rgb": rgb_np,
        "bbox_xyxy": [x1, y1, x2, y2],
        "projected_points": int(xy.shape[0]),
        "image_size": [int(width), int(height)],
    }


def _draw_candidate_crop(
    *,
    rgb: np.ndarray,
    bbox_xyxy: list[int],
    obj: DreamSceneObject,
    config: MllmVerificationConfig,
) -> Image.Image:
    image = Image.fromarray(rgb, mode="RGB")
    width, height = image.size
    x1, y1, x2, y2 = bbox_xyxy
    padding = max(int(config.crop_padding), 0)
    crop_x1 = max(0, x1 - padding)
    crop_y1 = max(0, y1 - padding)
    crop_x2 = min(width, x2 + padding)
    crop_y2 = min(height, y2 + padding)

    if crop_x2 - crop_x1 < config.min_crop_size:
        extra = (config.min_crop_size - (crop_x2 - crop_x1)) // 2 + 1
        crop_x1 = max(0, crop_x1 - extra)
        crop_x2 = min(width, crop_x2 + extra)
    if crop_y2 - crop_y1 < config.min_crop_size:
        extra = (config.min_crop_size - (crop_y2 - crop_y1)) // 2 + 1
        crop_y1 = max(0, crop_y1 - extra)
        crop_y2 = min(height, crop_y2 + extra)

    crop = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    local_bbox = [
        x1 - crop_x1,
        y1 - crop_y1,
        x2 - crop_x1,
        y2 - crop_y1,
    ]

    max_side = max(crop.size)
    if config.max_image_side > 0 and max_side > config.max_image_side:
        scale = config.max_image_side / float(max_side)
        new_size = (
            max(1, int(round(crop.size[0] * scale))),
            max(1, int(round(crop.size[1] * scale))),
        )
        crop = crop.resize(new_size)
        local_bbox = [int(round(v * scale)) for v in local_bbox]

    draw = ImageDraw.Draw(crop)
    thickness = max(3, max(crop.size) // 220)
    for offset in range(thickness):
        rect = [
            local_bbox[0] - offset,
            local_bbox[1] - offset,
            local_bbox[2] + offset,
            local_bbox[3] + offset,
        ]
        draw.rectangle(rect, outline=(255, 0, 0))

    label = f"candidate: {obj.class_name}"
    label_box = draw.textbbox((0, 0), label)
    label_w = label_box[2] - label_box[0]
    label_h = label_box[3] - label_box[1]
    label_x = max(0, min(local_bbox[0], crop.size[0] - label_w - 6))
    label_y = max(0, local_bbox[1] - label_h - 8)
    draw.rectangle(
        [label_x, label_y, label_x + label_w + 6, label_y + label_h + 6],
        fill=(255, 0, 0),
    )
    draw.text((label_x + 3, label_y + 3), label, fill=(255, 255, 255))
    return crop


def _build_mllm_client(config: MllmVerificationConfig):
    provider = config.provider.strip().lower()
    if provider == "openai":
        from dream.llms.openai_client import OpenaiClient

        return OpenaiClient(
            prompt=SCENE_GRAPH_MLLM_VERIFY_PROMPT,
            model=config.model or "gpt-5-mini",
            api_key=config.api_key or None,
            base_url=config.base_url or None,
            timeout_sec=config.timeout_sec,
        )
    if provider == "deepseek":
        from dream.llms.openai_client import OpenaiClient

        api_key = config.api_key or os.getenv("DEEPSEEK_API_KEY")
        base_url = config.base_url or os.getenv("DEEPSEEK_BASE_URL")
        if not api_key:
            raise ValueError(
                "DeepSeek mLLM verification requires DEEPSEEK_API_KEY, "
                "--mllm-api-key, or the DEEPSEEK_API_KEY placeholder in the build script."
            )
        if not base_url:
            raise ValueError(
                "DeepSeek mLLM verification requires DEEPSEEK_BASE_URL or --mllm-base-url. "
                "Fill the placeholder in tools/build_scene_graph_from_semantic_map.py "
                "if you prefer script-local configuration."
            )
        return OpenaiClient(
            prompt=SCENE_GRAPH_MLLM_VERIFY_PROMPT,
            model=config.model or "deepseek-v4-pro",
            api_key=api_key,
            base_url=base_url,
            timeout_sec=config.timeout_sec,
        )
    if provider == "qwen":
        from dream.llms.qwen_client import QwenClient

        return QwenClient(
            prompt=SCENE_GRAPH_MLLM_VERIFY_PROMPT,
            model=config.model or "qwen-vl-max-latest",
            base_url=config.base_url or None,
            api_key=config.api_key or None,
            timeout_sec=config.timeout_sec,
        )
    raise ValueError(f"Unsupported mLLM provider: {config.provider}")


def _json_from_response(response: str) -> dict[str, Any] | None:
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    candidate = match.group(0) if match else text
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _coerce_answer(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "y", "1"}:
            return True
        if lowered in {"false", "no", "n", "0"}:
            return False
    return None


def _parse_mllm_verify_response(response: str) -> dict[str, Any]:
    parsed = _json_from_response(response)
    answer: bool | None = None
    confidence: float | None = None
    caption = ""

    if parsed is not None:
        answer = _coerce_answer(parsed.get("answer"))
        raw_confidence = parsed.get("confidence")
        if raw_confidence is not None:
            try:
                confidence = float(raw_confidence)
            except (TypeError, ValueError):
                confidence = None
        raw_caption = parsed.get("caption")
        if raw_caption is not None:
            caption = str(raw_caption).strip()

    if answer is None:
        answer_match = re.search(r"\b(true|false|yes|no)\b", response, flags=re.IGNORECASE)
        if answer_match:
            answer = _coerce_answer(answer_match.group(1))

    if confidence is None:
        conf_match = re.search(r"confidence[^0-9.]*([01](?:\.\d+)?)", response, flags=re.IGNORECASE)
        if conf_match:
            confidence = float(conf_match.group(1))

    if confidence is None and answer is not None:
        confidence = 1.0
    if confidence is not None:
        confidence = float(np.clip(confidence, 0.0, 1.0))

    if not caption:
        caption = re.sub(r"\s+", " ", response).strip()[:300]

    return {
        "answer": answer,
        "confidence": confidence,
        "caption": caption,
        "raw_response": response,
    }


def verify_scene_objects_with_owl(
    *,
    semantic_map: dict[str, Any],
    objects: list[DreamSceneObject],
    config: ObjectVerificationConfig,
    device: str | None = None,
    progress: Callable[[str], None] | None = print,
) -> tuple[list[DreamSceneObject], list[dict[str, Any]]]:
    if not config.enabled:
        return objects, []

    if config.method != "owl":
        raise ValueError(f"Unsupported object verification method: {config.method}")

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    log(
        "[verify] loading OWL "
        f"version={config.owl_version}, threshold={config.confidence_threshold}"
    )
    from dream.perception.detection.owl import OwlPerception

    detector = OwlPerception(
        version=config.owl_version,
        device=device,
        confidence_threshold=config.confidence_threshold,
    )

    kept: list[DreamSceneObject] = []
    reports: list[dict[str, Any]] = []
    detection_cache: dict[tuple[int, str], tuple[Any, Any]] = {}

    for obj in objects:
        report: dict[str, Any] = {
            "object_id": obj.object_id,
            "class_name": obj.class_name,
            "is_part": bool(obj.is_part),
            "verified": False,
            "kept": False,
            "reason": "",
            "checked_obs_ids": [],
            "detections": [],
        }
        if obj.is_part and not config.verify_part_objects:
            report["verified"] = True
            report["kept"] = True
            report["reason"] = "part_verification_disabled"
            kept.append(obj)
            reports.append(report)
            continue

        obs_ids = [int(x) for x in obj.source_obs_ids[: max(config.max_frames_per_object, 0)]]
        if not obs_ids:
            report["reason"] = "no_source_observations"
            if config.keep_unverified:
                report["kept"] = True
                kept.append(obj)
            reports.append(report)
            continue

        verified_count = 0
        for obs_id in obs_ids:
            frame_index = _frame_index_for_obs_id(semantic_map, obs_id)
            if frame_index is None:
                report["detections"].append(
                    {"obs_id": obs_id, "status": "missing_frame"}
                )
                continue
            report["checked_obs_ids"].append(obs_id)
            cache_key = (frame_index, canonical_class_name(obj.class_name))
            if cache_key not in detection_cache:
                rgb, depth, camera_k, camera_pose = _frame_data(semantic_map, frame_index)
                point, bbox = detector.compute_obj_coord(
                    text=obj.class_name,
                    rgb=torch.as_tensor(to_numpy(rgb)),
                    depth=torch.as_tensor(to_numpy(depth)),
                    camera_K=torch.as_tensor(to_numpy(camera_k)),
                    camera_pose=torch.as_tensor(to_numpy(camera_pose)),
                    confidence_threshold=config.confidence_threshold,
                    depth_threshold=config.max_depth,
                    with_bbox=True,
                )
                detection_cache[cache_key] = (point, bbox)
            else:
                point, bbox = detection_cache[cache_key]

            if point is None:
                report["detections"].append(
                    {
                        "obs_id": obs_id,
                        "frame_index": frame_index,
                        "status": "no_owl_detection",
                    }
                )
                continue

            point_np = to_numpy(point, np.float32).reshape(3)
            matched, evidence = _point_matches_object(
                obj,
                point_np,
                bbox_margin=config.bbox_margin,
                max_center_distance=config.max_center_distance,
            )
            detection_report = {
                "obs_id": obs_id,
                "frame_index": frame_index,
                "status": "matched" if matched else "detected_but_far",
                **evidence,
            }
            if bbox is not None:
                detection_report["bbox_xyxy"] = [
                    round(float(x), 3) for x in to_numpy(bbox).reshape(-1).tolist()
                ]
            report["detections"].append(detection_report)
            if matched:
                verified_count += 1
                if verified_count >= config.min_verified_detections:
                    break

        report["verified_detections"] = int(verified_count)
        report["verified"] = verified_count >= config.min_verified_detections
        if report["verified"]:
            report["kept"] = True
            report["reason"] = "owl_verified"
            kept.append(obj)
        elif config.keep_unverified:
            report["kept"] = True
            report["reason"] = "unverified_kept_by_config"
            kept.append(obj)
        else:
            report["reason"] = "owl_unverified"
        reports.append(report)

    log(f"[verify] kept={len(kept)}/{len(objects)}")
    return kept, reports


def verify_scene_objects_with_mllm(
    *,
    semantic_map: dict[str, Any],
    objects: list[DreamSceneObject],
    config: MllmVerificationConfig,
    output_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = print,
) -> tuple[list[DreamSceneObject], list[dict[str, Any]]]:
    if not config.enabled:
        return objects, []

    def log(message: str) -> None:
        if progress is not None:
            progress(message)

    log(f"[mllm] loading provider={config.provider}, model={config.model or 'default'}")
    client = _build_mllm_client(config)
    debug_dir: Path | None = None
    if output_dir is not None and config.save_debug_images:
        debug_dir = Path(output_dir) / config.debug_image_subdir
        debug_dir.mkdir(parents=True, exist_ok=True)

    kept: list[DreamSceneObject] = []
    reports: list[dict[str, Any]] = []
    checked_objects = 0
    max_objects = int(config.max_objects)

    for obj in objects:
        report: dict[str, Any] = {
            "object_id": obj.object_id,
            "class_name": obj.class_name,
            "is_part": bool(obj.is_part),
            "verified": False,
            "kept": False,
            "reason": "",
            "checked_obs_ids": [],
            "positive_votes": 0,
            "negative_votes": 0,
            "responses": [],
        }

        if obj.is_part and not config.verify_part_objects:
            report["verified"] = True
            report["kept"] = True
            report["reason"] = "part_verification_disabled"
            kept.append(obj)
            reports.append(report)
            continue

        if max_objects > 0 and checked_objects >= max_objects:
            report["kept"] = True
            report["reason"] = "mllm_budget_skipped"
            kept.append(obj)
            reports.append(report)
            continue

        obs_ids = [int(x) for x in obj.source_obs_ids[: max(config.max_frames_per_object, 0)]]
        if not obs_ids:
            report["reason"] = "no_source_observations"
            if config.keep_unverified:
                report["kept"] = True
                kept.append(obj)
            reports.append(report)
            continue

        checked_objects += 1
        positive_votes = 0
        negative_votes = 0
        for obs_id in obs_ids:
            frame_index = _frame_index_for_obs_id(semantic_map, obs_id)
            if frame_index is None:
                report["responses"].append({"obs_id": obs_id, "status": "missing_frame"})
                continue

            projection = _project_object_bbox(
                obj=obj,
                semantic_map=semantic_map,
                frame_index=frame_index,
                config=config,
            )
            if projection is None:
                report["responses"].append(
                    {
                        "obs_id": obs_id,
                        "frame_index": frame_index,
                        "status": "projection_failed",
                    }
                )
                continue

            image = _draw_candidate_crop(
                rgb=projection["rgb"],
                bbox_xyxy=projection["bbox_xyxy"],
                obj=obj,
                config=config,
            )
            debug_path = None
            if debug_dir is not None:
                debug_path = debug_dir / f"{obj.object_id}_obs{obs_id}.png"
                image.save(debug_path)

            user_text = (
                f"Queried object class: {obj.class_name}\n"
                "Does the red rectangle contain this object class? "
                "Answer only for the highlighted candidate region."
            )
            try:
                response = client([image, user_text], verbose=False)
                parsed = _parse_mllm_verify_response(str(response))
                answer = parsed["answer"]
                confidence = parsed["confidence"]
                confident = confidence is not None and confidence >= config.confidence_threshold
                status = "positive" if answer is True and confident else "negative" if answer is False and confident else "inconclusive"
                if status == "positive":
                    positive_votes += 1
                elif status == "negative":
                    negative_votes += 1
                response_report = {
                    "obs_id": obs_id,
                    "frame_index": frame_index,
                    "status": status,
                    "answer": answer,
                    "confidence": confidence,
                    "caption": parsed["caption"],
                    "bbox_xyxy": projection["bbox_xyxy"],
                    "projected_points": projection["projected_points"],
                }
                if debug_path is not None:
                    response_report["debug_image"] = str(debug_path)
                report["responses"].append(response_report)
            except Exception as exc:
                report["responses"].append(
                    {
                        "obs_id": obs_id,
                        "frame_index": frame_index,
                        "status": "mllm_error",
                        "error": str(exc),
                    }
                )

            report["checked_obs_ids"].append(obs_id)
            if positive_votes >= config.min_positive_votes:
                break

        report["positive_votes"] = int(positive_votes)
        report["negative_votes"] = int(negative_votes)
        report["verified"] = positive_votes >= config.min_positive_votes
        if report["verified"]:
            report["kept"] = True
            report["reason"] = "mllm_verified"
            kept.append(obj)
        elif negative_votes > 0:
            report["reason"] = "mllm_rejected"
        elif config.keep_unverified:
            report["kept"] = True
            report["reason"] = "mllm_inconclusive_kept_by_config"
            kept.append(obj)
        else:
            report["reason"] = "mllm_unverified"
        reports.append(report)

    log(f"[mllm] kept={len(kept)}/{len(objects)}")
    return kept, reports
