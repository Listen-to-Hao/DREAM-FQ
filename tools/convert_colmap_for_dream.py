#!/usr/bin/env python3
"""Convert a COLMAP sparse model into DREAM-friendly camera files.

Output layout:
    output_dir/
      frames.json
      summary.json
      cameras.json
      rgb/<image_name>                         # symlink to original RGB
      intrinsics/<image_stem>.npy              # 3x3 K
      camera_pose/<image_stem>.npy             # 4x4 camera-to-world T_wc
      world_to_camera/<image_stem>.npy         # 4x4 COLMAP world-to-camera T_cw
      colmap_txt/{cameras,images,points3D}.txt # converted COLMAP text model
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


def qvec_to_rotmat(qvec: Iterable[float]) -> np.ndarray:
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qz * qx + 2 * qw * qy],
            [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
            [2 * qz * qx - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def parse_cameras_txt(path: Path) -> Dict[int, dict]:
    cameras: Dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(v) for v in parts[4:]]
            cameras[camera_id] = {
                "camera_id": camera_id,
                "model": model,
                "width": width,
                "height": height,
                "params": params,
                "K": camera_model_to_k(model, params).tolist(),
            }
    return cameras


def camera_model_to_k(model: str, params: List[float]) -> np.ndarray:
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[:3]
        fx = fy = f
    elif model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    elif model in {"SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"}:
        f, cx, cy = params[:3]
        fx = fy = f
    elif model in {"RADIAL", "RADIAL_FISHEYE"}:
        f, cx, cy = params[:3]
        fx = fy = f
    elif model in {"OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"}:
        fx, fy, cx, cy = params[:4]
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")

    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def parse_images_txt(path: Path) -> List[dict]:
    images: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        while True:
            header = f.readline()
            if not header:
                break
            header = header.strip()
            if not header or header.startswith("#"):
                continue

            parts = header.split()
            if len(parts) < 10:
                continue

            image_id = int(parts[0])
            qvec = [float(v) for v in parts[1:5]]
            tvec = [float(v) for v in parts[5:8]]
            camera_id = int(parts[8])
            name = " ".join(parts[9:])

            # Second line is POINTS2D; DREAM camera conversion does not need it.
            _ = f.readline()
            images.append(
                {
                    "image_id": image_id,
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": camera_id,
                    "name": name,
                }
            )
    return images


def run_colmap_model_converter(input_model: Path, output_txt: Path, force: bool) -> None:
    cameras_txt = output_txt / "cameras.txt"
    images_txt = output_txt / "images.txt"
    points_txt = output_txt / "points3D.txt"
    if not force and cameras_txt.exists() and images_txt.exists() and points_txt.exists():
        return

    if output_txt.exists():
        shutil.rmtree(output_txt)
    output_txt.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "colmap",
            "model_converter",
            "--input_path",
            str(input_model),
            "--output_path",
            str(output_txt),
            "--output_type",
            "TXT",
        ],
        check=True,
    )


def symlink_or_replace(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    rel_src = os.path.relpath(src, start=dst.parent)
    dst.symlink_to(rel_src)


def convert(args: argparse.Namespace) -> None:
    input_model = Path(args.input_model).expanduser().resolve()
    image_dir = Path(args.image_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    colmap_txt = output_dir / "colmap_txt"
    run_colmap_model_converter(input_model, colmap_txt, args.force)

    cameras = parse_cameras_txt(colmap_txt / "cameras.txt")
    images = parse_images_txt(colmap_txt / "images.txt")
    images = sorted(images, key=lambda item: item["name"])

    dirs = {
        "rgb": output_dir / "rgb",
        "intrinsics": output_dir / "intrinsics",
        "camera_pose": output_dir / "camera_pose",
        "world_to_camera": output_dir / "world_to_camera",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    frames = []
    missing_images = []
    for item in images:
        camera = cameras[item["camera_id"]]
        image_path = image_dir / item["name"]
        if not image_path.exists():
            missing_images.append(str(image_path))
            continue

        qvec = np.asarray(item["qvec"], dtype=np.float64)
        tvec = np.asarray(item["tvec"], dtype=np.float64)
        rot = qvec_to_rotmat(qvec)

        # COLMAP images store world-to-camera: x_cam = R * x_world + t.
        t_cw = np.eye(4, dtype=np.float64)
        t_cw[:3, :3] = rot
        t_cw[:3, 3] = tvec
        t_wc = np.linalg.inv(t_cw)

        k = np.asarray(camera["K"], dtype=np.float64)
        stem = Path(item["name"]).stem
        intrinsics_path = dirs["intrinsics"] / f"{stem}.npy"
        camera_pose_path = dirs["camera_pose"] / f"{stem}.npy"
        world_to_camera_path = dirs["world_to_camera"] / f"{stem}.npy"
        rgb_link = dirs["rgb"] / item["name"]

        np.save(intrinsics_path, k.astype(np.float32))
        np.save(camera_pose_path, t_wc.astype(np.float32))
        np.save(world_to_camera_path, t_cw.astype(np.float32))
        symlink_or_replace(image_path, rgb_link)

        frames.append(
            {
                "image_id": item["image_id"],
                "image_name": item["name"],
                "camera_id": item["camera_id"],
                "width": camera["width"],
                "height": camera["height"],
                "camera_model": camera["model"],
                "camera_params": camera["params"],
                "rgb_path": str(image_path),
                "rgb_link": str(rgb_link),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "world_to_camera_path": str(world_to_camera_path),
                "depth_path": None,
                "qvec": item["qvec"],
                "tvec": item["tvec"],
            }
        )

    cameras_json = output_dir / "cameras.json"
    frames_json = output_dir / "frames.json"
    summary_json = output_dir / "summary.json"

    summary = {
        "input_model": str(input_model),
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "colmap_txt_dir": str(colmap_txt),
        "num_cameras": len(cameras),
        "num_registered_images_in_colmap": len(images),
        "num_converted_frames": len(frames),
        "num_missing_rgb_files": len(missing_images),
        "missing_rgb_files": missing_images[:20],
        "note": (
            "camera_pose/*.npy is camera-to-world T_wc. "
            "world_to_camera/*.npy is the original COLMAP world-to-camera T_cw. "
            "Depth is not generated here; fill depth_path in frames.json or match by image_name later."
        ),
    }

    cameras_json.write_text(json.dumps(cameras, indent=2, ensure_ascii=False), encoding="utf-8")
    frames_json.write_text(json.dumps({"summary": summary, "frames": frames}, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-model", required=True, help="COLMAP sparse model directory, e.g. sparse/0")
    parser.add_argument("--image-dir", required=True, help="Directory containing RGB images referenced by COLMAP")
    parser.add_argument("--output-dir", required=True, help="Output directory for DREAM-friendly files")
    parser.add_argument("--force", action="store_true", help="Regenerate COLMAP TXT model if it already exists")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
