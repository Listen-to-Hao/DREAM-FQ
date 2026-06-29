#!/usr/bin/env python3
"""Parse a natural-language mobile-manipulation instruction for DREAM.

This script does not read semantic_map.pkl and does not touch the current scene.
It only asks an LLM to turn an instruction into:

1. target object,
2. all reference objects,
3. relations between target/reference objects,
4. suggested DREAM semantic-point clustering parameters.

The suggestions are common-sense priors for later semantic-map querying. They
must still be validated on the actual map because score distributions are
scene- and model-dependent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "instruction_parsing"
)
DEFAULT_SCENE_MAP = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/semantic_map.pkl"
)
DEFAULT_SCENE_OUTPUT_DIR = (
    "/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/"
    "office_colmap_retry_mapping_full/visualization/instruction_execution"
)
DEFAULT_API_KEY_FILE = "/home/fq/BJHYZJ_FQ/DREAM/.secrets/llm_api_key"

# Optional local testing shortcut.
# Fill this only in a private copy, and clear it before sharing or committing code.
HARDCODED_LLM_API_KEY = ""

def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z._-]+", "_", text.strip())
    return slug.strip("_") or "instruction"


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


def normalize_text(text: Any) -> str:
    return str(text or "").strip().lower()


def clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except Exception:
        return default
    return max(low, min(high, number))


def clamp_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return max(low, min(high, number))


def object_size_prior(name: str) -> str:
    name = name.lower()
    if any(word in name for word in ["door", "wall", "floor", "ceiling", "window", "table", "sofa", "cabinet", "shelf"]):
        return "large"
    if any(word in name for word in ["computer", "monitor", "chair", "trash can", "backpack", "laptop"]):
        return "medium"
    if any(word in name for word in ["cup", "bottle", "pepper", "apple", "remote", "mouse", "phone"]):
        return "small"
    return "medium"


def default_param_profile(name: str, role: str) -> dict[str, Any]:
    size = object_size_prior(name)
    if size == "large":
        top_k = 1600
        eps = 0.75
        max_clusters = 10 if role == "reference" else 12
        min_points = 12
    elif size == "small":
        top_k = 2500
        eps = 0.35
        max_clusters = 20
        min_points = 3
    else:
        top_k = 2000
        eps = 0.55
        max_clusters = 15
        min_points = 4

    return {
        "top_k_points": top_k,
        "cluster_eps": eps,
        "min_cluster_points": min_points,
        "max_clusters": max_clusters,
        "min_score": 0.0,
        "rationale": f"Default {size}-object prior for DREAM semantic-point clustering.",
    }


def sanitize_param_profile(raw: dict[str, Any] | None, name: str, role: str) -> dict[str, Any]:
    default = default_param_profile(name, role)
    raw = raw or {}
    return {
        "top_k_points": clamp_int(
            raw.get("top_k_points"),
            low=200,
            high=5000,
            default=default["top_k_points"],
        ),
        "cluster_eps": clamp_float(
            raw.get("cluster_eps"),
            low=0.15,
            high=1.50,
            default=default["cluster_eps"],
        ),
        "min_cluster_points": clamp_int(
            raw.get("min_cluster_points"),
            low=2,
            high=50,
            default=default["min_cluster_points"],
        ),
        "max_clusters": clamp_int(
            raw.get("max_clusters"),
            low=1,
            high=50,
            default=default["max_clusters"],
        ),
        "min_score": clamp_float(
            raw.get("min_score"),
            low=0.0,
            high=0.5,
            default=default["min_score"],
        ),
        "rationale": str(raw.get("rationale") or default["rationale"]),
    }


def normalize_relation(relation: str) -> str:
    """Keep the LLM's intended relation as free-form text.

    The execution selector receives this relation text plus the original instruction
    and decides how to apply it. We intentionally avoid mapping relations to a
    fixed enum here.
    """
    return str(relation or "").strip().lower() or "related to"


def normalize_llm_output(raw: dict[str, Any], instruction: str) -> dict[str, Any]:
    target = raw.get("target") or {}
    if isinstance(target, str):
        target = {"name": target, "query": target}
    target_name = normalize_text(target.get("name") or target.get("query"))
    target_query = normalize_text(target.get("query") or target_name)

    references = []
    raw_refs = raw.get("references") or raw.get("reference_objects") or []
    if isinstance(raw_refs, dict):
        raw_refs = [raw_refs]
    for i, ref in enumerate(raw_refs):
        if isinstance(ref, str):
            ref = {"name": ref, "query": ref}
        name = normalize_text(ref.get("name") or ref.get("query"))
        query = normalize_text(ref.get("query") or name)
        if not name:
            continue
        references.append(
            {
                "id": ref.get("id") or f"R{i + 1}",
                "name": name,
                "query": query,
                "role": ref.get("role", "reference"),
                "attributes": ref.get("attributes", []),
                "description": ref.get("description", ""),
                "dream_clustering": sanitize_param_profile(
                    ref.get("dream_clustering"),
                    query,
                    role="reference",
                ),
            }
        )

    relations = []
    raw_relations = raw.get("relations") or []
    if isinstance(raw_relations, dict):
        raw_relations = [raw_relations]
    for relation in raw_relations:
        subject = relation.get("subject") or relation.get("target") or "target"
        obj = relation.get("object") or relation.get("reference") or (references[0]["id"] if references else "")
        notes = relation.get("notes", "")
        relations.append(
            {
                "subject": subject,
                "relation": normalize_relation(relation.get("relation")),
                "relation_original_phrase": str(
                    relation.get("relation_original_phrase")
                    or relation.get("original_phrase")
                    or relation.get("relation")
                    or ""
                ),
                "relation_interpretation": str(relation.get("relation_interpretation") or ""),
                "object": obj,
                "distance_mode": relation.get("distance_mode", "xy"),
                "priority": clamp_int(relation.get("priority"), 1, 20, len(relations) + 1),
                "notes": notes,
            }
        )

    if target_name and references and not relations:
        relations.append(
            {
                "subject": "target",
                "relation": "related to",
                "relation_original_phrase": "",
                "relation_interpretation": "No explicit relation was returned by the LLM.",
                "object": references[0]["id"],
                "distance_mode": "xy",
                "priority": 1,
                "notes": "Default relation inserted because no relation was returned.",
            }
        )

    if not target_name:
        raise ValueError(f"LLM output missing target object: {raw}")

    return {
        "instruction": instruction,
        "target": {
            "id": target.get("id", "target"),
            "name": target_name,
            "query": target_query,
            "attributes": target.get("attributes", []),
            "description": target.get("description", ""),
            "dream_clustering": sanitize_param_profile(
                target.get("dream_clustering"),
                target_query,
                role="target",
            ),
        },
        "references": references,
        "relations": sorted(relations, key=lambda item: item["priority"]),
        "global_strategy": {
            "candidate_selection": raw.get("global_strategy", {}).get(
                "candidate_selection",
                "Use DREAM semantic point top-k retrieval, cluster spatially, then ask an LLM selector to choose from candidate coordinates.",
            )
            if isinstance(raw.get("global_strategy"), dict)
            else "Use DREAM semantic point top-k retrieval, cluster spatially, then ask an LLM selector to choose from candidate coordinates.",
            "needs_visual_verification": bool(
                raw.get("global_strategy", {}).get("needs_visual_verification", True)
            )
            if isinstance(raw.get("global_strategy"), dict)
            else True,
        },
        "uncertainties": raw.get("uncertainties", []),
        "notes": raw.get("notes", ""),
    }


def heuristic_parse(instruction: str) -> dict[str, Any]:
    raw = instruction.strip()
    lowered = raw.lower()
    target = None
    refs: list[str] = []

    match = re.search(
        r"(?:find|select|locate|pick)?\s*(?:the\s+)?(.+?)\s+"
        r"((?:closest|nearest|farest|farthest|furthest)\s+(?:to|from))\s+(?:the\s+)?(.+)",
        lowered,
    )
    if match:
        target = normalize_text(match.group(1))
        relation_phrase = normalize_text(match.group(2))
        refs.append(normalize_text(match.group(3)))
    else:
        relation_phrase = "related to"

    if target is None:
        found = []
        known_entities = [
            "computer",
            "monitor",
            "laptop",
            "door",
            "table",
            "chair",
            "cabinet",
            "sofa",
            "window",
            "bottle",
            "cup",
            "pepper",
        ]
        for entity in known_entities:
            if re.search(rf"\b{re.escape(entity)}\b", lowered):
                found.append(entity)
        if len(found) >= 2:
            refs.append(found[0])
            target = found[-1]
    if not target:
        raise ValueError("Heuristic parser failed; use --parser llm for this instruction.")
    fake = {
        "target": {"name": target, "query": target},
        "references": [{"id": "R1", "name": refs[0], "query": refs[0]}] if refs else [],
        "relations": [
            {
                "subject": "target",
                "relation": relation_phrase,
                "relation_original_phrase": relation_phrase,
                "relation_interpretation": "Parsed by local heuristic fallback; use --parser llm for robust relation understanding.",
                "object": "R1",
                "distance_mode": "xy",
                "priority": 1,
            }
        ]
        if refs
        else [],
        "notes": "Parsed by local heuristic fallback.",
    }
    return normalize_llm_output(fake, instruction)


def llm_parse_instruction(
    instruction: str,
    *,
    api_key: str,
    base_url: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    system_prompt = """You are an instruction parser for a DREAM robot semantic-memory system.

Return only a strict JSON object. Do not include markdown.

The input is a natural-language robot instruction. You must extract:
1. the target object to be found/manipulated,
2. all reference objects mentioned or implied,
3. relations between the target and references,
4. common-sense parameter suggestions for later DREAM semantic-point clustering.

Schema:
{
  "target": {
    "id": "target",
    "name": "English noun phrase",
    "query": "open-vocabulary search phrase for DREAM/SigLIP",
    "attributes": ["optional attributes"],
    "description": "brief target description",
    "dream_clustering": {
      "top_k_points": 2000,
      "cluster_eps": 0.55,
      "min_cluster_points": 4,
      "max_clusters": 15,
      "min_score": 0.0,
      "rationale": "why these parameters are suggested"
    }
  },
  "references": [
    {
      "id": "R1",
      "name": "English noun phrase",
      "query": "open-vocabulary search phrase for DREAM/SigLIP",
      "role": "reference",
      "attributes": [],
      "description": "",
      "dream_clustering": {
        "top_k_points": 1600,
        "cluster_eps": 0.75,
        "min_cluster_points": 12,
        "max_clusters": 10,
        "min_score": 0.0,
        "rationale": "why these parameters are suggested"
      }
    }
  ],
  "relations": [
    {
      "subject": "target",
      "relation": "free-form English relation phrase, e.g. closest to / farthest from / on / under / inside / left of",
      "relation_original_phrase": "exact phrase copied or corrected from the instruction",
      "relation_interpretation": "brief explanation of what this relation means geometrically or semantically",
      "object": "R1",
      "distance_mode": "xy",
      "priority": 1,
      "notes": ""
    }
  ],
  "global_strategy": {
    "candidate_selection": "short strategy",
    "needs_visual_verification": true
  },
  "uncertainties": [],
  "notes": ""
}

Relation guidance:
- Do not force the relation into a fixed enum.
- Preserve the user's intended relation as a concise English phrase.
- Correct obvious typos in the relation phrase when the intent is clear.
- Examples: "closest to", "farthest from", "on top of", "under", "inside", "left of", "in front of", "between", "same object as".
- If the user writes "farest", interpret it as "farthest", but keep the relation as a farthest-style phrase, not closest.
- Put your geometric or semantic interpretation in relation_interpretation.

Parameter guidance for DREAM semantic-point clustering:
- top_k_points controls semantic candidate recall. Use higher values for small, ambiguous, or repeated objects.
- cluster_eps is the DBSCAN spatial radius in the map coordinate frame. Use smaller values for small tabletop objects and larger values for large structures.
- min_cluster_points removes tiny noisy clusters. Use lower values for small objects and higher values for large surfaces.
- max_clusters should be high when many repeated instances may exist.
- Do not pretend these parameters are exact; provide a common-sense prior.

Typical priors:
- medium repeated objects such as computer/monitor/chair: top_k_points 1500-2500, cluster_eps 0.45-0.70, min_cluster_points 3-6.
- large references such as door/table/cabinet/window: top_k_points 1000-2000, cluster_eps 0.65-1.00, min_cluster_points 8-20.
- small objects such as cup/bottle/pepper/remote: top_k_points 2000-4000, cluster_eps 0.25-0.45, min_cluster_points 2-5.

The user input is expected to be English.
For "find the computer closest to the door", target is computer, reference is door, relation is "closest to", distance_mode is xy.
For "find the computer farthest from the door", target is computer, reference is door, relation is "farthest from", distance_mode is xy.
If the user misspells farthest as "farest", still return a farthest-style relation phrase.
"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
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
        raise RuntimeError(f"LLM HTTP error {exc.code}: {detail}") from exc
    data = json.loads(body)
    content = data["choices"][0]["message"]["content"]
    return normalize_llm_output(extract_json_object(content), instruction)


def run_command(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("[run]", " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run(cmd, cwd=str(cwd), check=True, env=merged_env)


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def reference_by_id(parsed: dict[str, Any], ref_id: str) -> dict[str, Any]:
    for reference in parsed.get("references", []):
        if reference.get("id") == ref_id:
            return reference
    if parsed.get("references"):
        return parsed["references"][0]
    raise ValueError("No reference object is available for scene execution.")


def cluster_profile(obj: dict[str, Any]) -> dict[str, Any]:
    return obj.get("dream_clustering") or default_param_profile(obj.get("query", ""), "target")


def write_execution_index(
    run_dir: Path,
    *,
    parsed: dict[str, Any],
    execution: dict[str, Any],
) -> Path:
    result = execution["relation_result"]
    selection = result["selection"]
    target = selection["selected_target"]
    reference = selection["selected_reference"]
    pair = selection["selected_pair"]
    target_center = [round(float(x), 4) for x in target["center"]]
    reference_center = [round(float(x), 4) for x in reference["center"]]

    relation_index = Path(execution["relation_index"])
    relation_3d = Path(execution["relation_3d"])
    target_2d = Path(execution["target_2d_index"])
    reference_2d = Path(execution["reference_2d_index"])

    def rel(path: Path) -> str:
        return str(path.relative_to(run_dir))

    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>DREAM Instruction Execution</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;line-height:1.5}}
code{{background:#f5f5f5;padding:2px 4px}}
pre{{background:#f8f8f8;padding:12px;overflow:auto}}
table{{border-collapse:collapse;width:100%;margin-top:16px}}
th,td{{border:1px solid #ddd;padding:8px;text-align:left}}
th{{background:#f4f4f4}}
</style></head><body>
<h1>DREAM Instruction Execution</h1>
<p><b>Instruction:</b> {parsed['instruction']}</p>
<h2>Parsed Task</h2>
<pre>{json.dumps(parsed, ensure_ascii=False, indent=2)}</pre>
<h2>Selected Target Coordinate</h2>
<p>Target: <b>{parsed['target']['query']}</b> cluster C{target['cluster_id']}</p>
<p>Target center: <code>{target_center}</code></p>
<p>Target best point: <code>{[round(float(x), 4) for x in target['best_point']]}</code></p>
<p>Reference: <b>{execution['reference_query']}</b> cluster C{reference['cluster_id']}</p>
<p>Reference center: <code>{reference_center}</code></p>
<p>Distance ({execution['distance_mode']}): <code>{float(pair['distance']):.4f}</code></p>
<p>Execution note: {execution['execution_note']}</p>
<h2>Verification Outputs</h2>
<ul>
  <li><a href="{rel(relation_index)}">Relation selection overview</a></li>
  <li><a href="{rel(relation_3d)}">Interactive 3D relation visualization</a></li>
  <li><a href="{rel(target_2d)}">2D target candidate annotations</a></li>
  <li><a href="{rel(reference_2d)}">2D reference candidate annotations</a></li>
</ul>
<h2>Candidate Pair Ranking</h2>
<table><tr><th>Rank</th><th>Target Cluster</th><th>Reference Cluster</th><th>Distance</th></tr>
"""
    for i, ranked in enumerate(selection["all_pairs_sorted"][:20], start=1):
        html += (
            f"<tr><td>{i}</td><td>C{ranked['target_cluster_id']}</td>"
            f"<td>C{ranked['reference_cluster_id']}</td>"
            f"<td>{float(ranked['distance']):.4f}</td></tr>\n"
        )
    html += "</table></body></html>"

    index_path = run_dir / "index.html"
    index_path.write_text(html)
    return index_path


def execute_on_scene(
    *,
    parsed: dict[str, Any],
    map_path: Path,
    output_root: Path,
    skip_2d: bool,
    scene_selector: str,
    scene_selection_order: str,
    llm_api_key: str | None,
    llm_api_key_env: str,
    llm_api_key_file: str | None,
    llm_base_url: str,
    llm_model: str,
    llm_timeout: float,
) -> dict[str, Any]:
    if not parsed.get("references"):
        raise ValueError("Scene execution requires at least one reference object.")
    if not parsed.get("relations"):
        raise ValueError("Scene execution requires at least one target-reference relation.")

    repo_dir = Path(__file__).resolve().parents[1]
    relation = parsed["relations"][0]
    reference = reference_by_id(parsed, relation.get("object", ""))
    selector_relation = relation["relation"]
    execution_note = (
        "DREAM retrieved target/reference candidate clusters; the LLM selector chose "
        "from candidate coordinates using the original relation text."
        if scene_selector == "llm"
        else "DREAM retrieved target/reference candidate clusters; geometry fallback selected a distance-ranked pair."
    )

    target = parsed["target"]
    target_params = cluster_profile(target)
    reference_params = cluster_profile(reference)

    run_dir = output_root / f"{int(time.time())}_{slugify(parsed['instruction'])[:80]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "structured_parse.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2))

    relation_base = run_dir / "relation_selection"
    relation_cmd = [
        sys.executable,
        "tools/select_semantic_relation.py",
        "--map",
        str(map_path),
        "--instruction",
        parsed["instruction"],
        "--target",
        target["query"],
        "--reference",
        reference["query"],
        "--relation",
        selector_relation,
        "--distance-mode",
        relation.get("distance_mode", "xy"),
        "--output-dir",
        str(relation_base),
        "--target-top-k",
        str(target_params["top_k_points"]),
        "--reference-top-k",
        str(reference_params["top_k_points"]),
        "--target-eps",
        str(target_params["cluster_eps"]),
        "--reference-eps",
        str(reference_params["cluster_eps"]),
        "--target-min-cluster-points",
        str(target_params["min_cluster_points"]),
        "--reference-min-cluster-points",
        str(reference_params["min_cluster_points"]),
        "--min-target-score",
        str(target_params["min_score"]),
        "--min-reference-score",
        str(reference_params["min_score"]),
        "--min-target-points",
        str(target_params["min_cluster_points"]),
        "--min-reference-points",
        str(reference_params["min_cluster_points"]),
        "--max-target-clusters",
        str(target_params["max_clusters"]),
        "--max-reference-clusters",
        str(reference_params["max_clusters"]),
        "--selector",
        scene_selector,
        "--selection-order",
        scene_selection_order,
        "--llm-api-key-env",
        llm_api_key_env,
        "--llm-api-key-file",
        str(llm_api_key_file or ""),
        "--llm-base-url",
        llm_base_url,
        "--llm-model",
        llm_model,
        "--llm-timeout",
        str(llm_timeout),
    ]
    selector_env = {llm_api_key_env: llm_api_key} if scene_selector == "llm" and llm_api_key else None
    run_command(relation_cmd, cwd=repo_dir, env=selector_env)

    relation_dir = (
        relation_base
        / f"{slugify(target['query'])}_{selector_relation}_{slugify(reference['query'])}"
    )
    relation_json = relation_dir / "relation_selection_result.json"
    relation_result = load_json(relation_json)

    annotation_base = run_dir / "semantic_2d_annotations"
    target_2d_index = annotation_base / slugify(target["query"]) / "index.html"
    reference_2d_index = annotation_base / slugify(reference["query"]) / "index.html"
    if not skip_2d:
        for obj, params, role in [
            (target, target_params, "target"),
            (reference, reference_params, "reference"),
        ]:
            annotate_cmd = [
                sys.executable,
                "tools/annotate_2d_semantic_candidates.py",
                "--map",
                str(map_path),
                "--query",
                obj["query"],
                "--output-dir",
                str(annotation_base),
                "--top-k-points",
                str(params["top_k_points"]),
                "--cluster-eps",
                str(params["cluster_eps"]),
                "--min-cluster-points",
                str(params["min_cluster_points"]),
                "--max-clusters",
                str(params["max_clusters"]),
                "--num-frames",
                "8",
            ]
            print(f"[2d] annotating {role}: {obj['query']}", flush=True)
            run_command(annotate_cmd, cwd=repo_dir)
    else:
        target_2d_index = relation_dir / "index.html"
        reference_2d_index = relation_dir / "index.html"

    execution = {
        "run_dir": str(run_dir),
        "map": str(map_path),
        "target_query": target["query"],
        "reference_query": reference["query"],
        "original_relation": relation["relation"],
        "executed_relation": selector_relation,
        "scene_selector": scene_selector,
        "scene_selection_order": scene_selection_order,
        "distance_mode": relation.get("distance_mode", "xy"),
        "execution_note": execution_note,
        "relation_result_json": str(relation_json),
        "relation_index": str(relation_dir / "index.html"),
        "relation_3d": str(relation_dir / "relation_selection_3d.html"),
        "target_2d_index": str(target_2d_index),
        "reference_2d_index": str(reference_2d_index),
        "relation_result": relation_result,
    }
    (run_dir / "execution_summary.json").write_text(
        json.dumps({k: v for k, v in execution.items() if k != "relation_result"}, ensure_ascii=False, indent=2)
    )
    index_path = write_execution_index(run_dir, parsed=parsed, execution=execution)
    execution["index"] = str(index_path)
    return execution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--parser", default="llm", choices=["llm", "heuristic"])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--execute-on-scene",
        action="store_true",
        help="After parsing, execute the first target-reference relation on the saved DREAM semantic map.",
    )
    parser.add_argument("--map", default=DEFAULT_SCENE_MAP)
    parser.add_argument("--scene-output-dir", default=DEFAULT_SCENE_OUTPUT_DIR)
    parser.add_argument(
        "--scene-selector",
        default="llm",
        choices=["llm", "geometry"],
        help="When --execute-on-scene is used, choose final target by LLM over candidate coordinates or by geometry fallback.",
    )
    parser.add_argument(
        "--scene-selection-order",
        default="llm_free",
        choices=["llm_free", "reference_first", "pairwise"],
        help=(
            "llm_free gives the second LLM all candidate pairs and lets it infer the relation. "
            "reference_first and pairwise are deterministic/fallback-style constraints."
        ),
    )
    parser.add_argument("--skip-2d", action="store_true", help="Skip 2D annotation during scene execution.")
    parser.add_argument("--llm-api-key-env", default="LLM_API_KEY")
    parser.add_argument(
        "--llm-api-key-file",
        default=os.environ.get("LLM_API_KEY_FILE", DEFAULT_API_KEY_FILE),
        help="Local secret file. Env var still takes precedence.",
    )
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "deepseek-chat"))
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    args = parser.parse_args()

    api_key = None
    if args.parser == "llm":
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
        result = llm_parse_instruction(
            args.instruction,
            api_key=api_key,
            base_url=args.llm_base_url,
            model=args.llm_model,
            timeout=args.llm_timeout,
        )
        result["parser"] = {
            "type": "llm",
            "base_url": args.llm_base_url,
            "model": args.llm_model,
        }
    else:
        result = heuristic_parse(args.instruction)
        result["parser"] = {"type": "heuristic"}

    if args.execute_on_scene and args.scene_selector == "llm" and not api_key:
        api_key = read_api_key(
            args.llm_api_key_env,
            args.llm_api_key_file,
            fallback_key=HARDCODED_LLM_API_KEY,
        )
        if not api_key:
            raise RuntimeError(
                f"Scene LLM selector needs an API key. Set {args.llm_api_key_env} or put the key in "
                f"{args.llm_api_key_file}, or fill HARDCODED_LLM_API_KEY for private local testing."
            )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else output_dir / f"{int(time.time())}_{slugify(args.instruction)[:80]}.json"
    )
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[done] wrote {output_path}", flush=True)

    if args.execute_on_scene:
        execution = execute_on_scene(
            parsed=result,
            map_path=Path(args.map).expanduser().resolve(),
            output_root=Path(args.scene_output_dir).expanduser().resolve(),
            skip_2d=args.skip_2d,
            scene_selector=args.scene_selector,
            scene_selection_order=args.scene_selection_order,
            llm_api_key=api_key,
            llm_api_key_env=args.llm_api_key_env,
            llm_api_key_file=args.llm_api_key_file,
            llm_base_url=args.llm_base_url,
            llm_model=args.llm_model,
            llm_timeout=args.llm_timeout,
        )
        selection = execution["relation_result"]["selection"]
        selected_target = selection["selected_target"]
        matched_reference = selection["selected_reference"]
        print("[scene execution]", flush=True)
        print(f"  index={execution['index']}", flush=True)
        print(
            "  selected {} C{} center={}".format(
                result["target"]["query"],
                selected_target["cluster_id"],
                [round(float(x), 4) for x in selected_target["center"]],
            ),
            flush=True,
        )
        print(
            "  matched {} C{} center={}".format(
                execution["reference_query"],
                matched_reference["cluster_id"],
                [round(float(x), 4) for x in matched_reference["center"]],
            ),
            flush=True,
        )
        print(
            f"  distance={selection['selected_pair']['distance']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
