#!/usr/bin/env python3
"""Regenerate HTML visualizations for an offline DREAM scene graph result."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.visualization import write_visualizations  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing scene_graph.pkl and scene_objects.pkl.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Visualization output directory. Defaults to --input-dir.",
    )
    parser.add_argument("--no-render-png", action="store_true")
    parser.add_argument("--no-debug-ply", action="store_true")
    parser.add_argument("--max-points", type=int, default=80000)
    return parser.parse_args()


def load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else input_dir
    graph = load_pickle(input_dir / "scene_graph.pkl")
    objects = load_pickle(input_dir / "scene_objects.pkl")
    paths = write_visualizations(
        output_dir,
        graph,
        objects,
        render_png=not args.no_render_png,
        write_ply=not args.no_debug_ply,
        max_ply_points=args.max_points,
    )
    print("[visualization]")
    for key, value in paths.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
