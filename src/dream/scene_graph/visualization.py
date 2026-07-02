from __future__ import annotations

import html
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np

from dream.scene_graph.schema import DreamSceneGraph, DreamSceneObject


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _node_color(node_class: str, relation: str | None, is_part: bool) -> str:
    if node_class == "floor":
        return "#dddddd"
    if is_part:
        return "#f6b26b"
    if relation == "inside":
        return "#b6d7a8"
    return "#9fc5e8"


def write_graph_dot(graph: DreamSceneGraph, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "digraph DreamSceneGraph {",
        "  graph [rankdir=TB];",
        "  node [shape=box, style=\"rounded,filled\", fontname=\"Arial\"];",
        "  edge [fontname=\"Arial\"];",
    ]
    for node_id, node in graph.nodes.items():
        label = f"{node.class_name}\\n{node_id}"
        color = _node_color(node.class_name, node.parent_relation, node.is_part)
        lines.append(
            f'  "{_dot_escape(node_id)}" [label="{_dot_escape(label)}", fillcolor="{color}"];'
        )
    for edge in graph.edges:
        color = "#38761d" if edge.relation == "inside" else "#666666"
        if edge.relation == "belong":
            color = "#e69138"
        lines.append(
            f'  "{_dot_escape(edge.parent_id)}" -> "{_dot_escape(edge.child_id)}" '
            f'[label="{_dot_escape(edge.relation)}", color="{color}"];'
        )
    lines.append("}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def render_dot_to_png(dot_path: str | Path, png_path: str | Path) -> Path | None:
    dot_bin = shutil.which("dot")
    if dot_bin is None:
        return None
    output_path = Path(png_path)
    subprocess.run(
        [dot_bin, "-Tpng", str(dot_path), "-o", str(output_path)],
        check=True,
    )
    return output_path


def _edge_color(relation: str | None) -> str:
    if relation == "inside":
        return "#2e7d32"
    if relation == "belong":
        return "#ef6c00"
    if relation == "on":
        return "#546e7a"
    return "#777777"


def _relation_badge(relation: str | None) -> str:
    if relation == "inside":
        return "inside"
    if relation == "belong":
        return "belong"
    if relation == "on":
        return "on"
    return relation or "root"


def _compute_tree_layout(graph: DreamSceneGraph) -> tuple[dict[str, tuple[float, float]], int, int]:
    children = {node_id: list(node.children) for node_id, node in graph.nodes.items()}
    levels: list[list[str]] = []
    visited: set[str] = set()
    frontier = [graph.root_id] if graph.root_id in graph.nodes else []
    while frontier:
        levels.append(frontier)
        visited.update(frontier)
        next_frontier: list[str] = []
        for node_id in frontier:
            for child_id in children.get(node_id, []):
                if child_id not in visited and child_id in graph.nodes:
                    next_frontier.append(child_id)
        frontier = next_frontier
    orphans = sorted(node_id for node_id in graph.nodes if node_id not in visited)
    if orphans:
        levels.append(orphans)

    x_gap = 190
    y_gap = 145
    margin_x = 90
    margin_y = 70
    max_level = max((len(level) for level in levels), default=1)
    width = max(900, margin_x * 2 + max_level * x_gap)
    height = max(360, margin_y * 2 + max(len(levels), 1) * y_gap)
    positions: dict[str, tuple[float, float]] = {}
    for depth, level in enumerate(levels):
        total_width = (len(level) - 1) * x_gap
        start_x = width / 2 - total_width / 2
        y = margin_y + depth * y_gap
        for i, node_id in enumerate(level):
            positions[node_id] = (start_x + i * x_gap, y)
    return positions, width, height


def write_graph_html(graph: DreamSceneGraph, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    positions, width, height = _compute_tree_layout(graph)
    node_w = 150
    node_h = 62
    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="DREAM scene graph">',
        "<defs>",
        '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">',
        '<feDropShadow dx="0" dy="2" stdDeviation="2" flood-color="#000" flood-opacity="0.16"/>',
        "</filter>",
        "</defs>",
    ]
    for edge in graph.edges:
        if edge.parent_id not in positions or edge.child_id not in positions:
            continue
        px, py = positions[edge.parent_id]
        cx, cy = positions[edge.child_id]
        color = _edge_color(edge.relation)
        mid_x = (px + cx) / 2
        mid_y = (py + cy) / 2
        svg_parts.append(
            f'<path d="M {px:.1f} {py + node_h / 2:.1f} C {px:.1f} {mid_y:.1f}, '
            f'{cx:.1f} {mid_y:.1f}, {cx:.1f} {cy - node_h / 2:.1f}" '
            f'stroke="{color}" stroke-width="2.2" fill="none"/>'
        )
        svg_parts.append(
            f'<text x="{mid_x:.1f}" y="{mid_y - 6:.1f}" class="edge-label" '
            f'fill="{color}">{html.escape(edge.relation)}</text>'
        )
    for node_id, node in graph.nodes.items():
        if node_id not in positions:
            continue
        x, y = positions[node_id]
        color = _node_color(node.class_name, node.parent_relation, node.is_part)
        relation = _relation_badge(node.parent_relation)
        svg_parts.append(
            f'<g class="node" data-node="{html.escape(node_id)}">'
            f'<rect x="{x - node_w / 2:.1f}" y="{y - node_h / 2:.1f}" '
            f'width="{node_w}" height="{node_h}" rx="8" fill="{color}" '
            f'stroke="#31424f" stroke-width="1.1" filter="url(#shadow)"/>'
            f'<text x="{x:.1f}" y="{y - 8:.1f}" class="node-class">{html.escape(node.class_name)}</text>'
            f'<text x="{x:.1f}" y="{y + 11:.1f}" class="node-id">{html.escape(node_id)}</text>'
            f'<text x="{x:.1f}" y="{y + 28:.1f}" class="node-relation">{html.escape(relation)}</text>'
            "</g>"
        )
    svg_parts.append("</svg>")

    relation_rows = []
    for edge in graph.edges:
        child = graph.nodes.get(edge.child_id)
        parent = graph.nodes.get(edge.parent_id)
        relation_rows.append(
            "<tr>"
            f"<td>{html.escape(edge.child_id)}</td>"
            f"<td>{html.escape(child.class_name if child else '')}</td>"
            f"<td><span class=\"badge {html.escape(edge.relation)}\">{html.escape(edge.relation)}</span></td>"
            f"<td>{html.escape(edge.parent_id)}</td>"
            f"<td>{html.escape(parent.class_name if parent else '')}</td>"
            f"<td>{edge.confidence:.3f}</td>"
            "</tr>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>DREAM Scene Graph</title>
<style>
body{{font-family:Arial,"Noto Sans CJK SC",sans-serif;margin:0;background:#f6f7f9;color:#17212b}}
header{{padding:18px 24px;background:#17212b;color:white}}
main{{padding:20px 24px 32px}}
.panel{{background:white;border:1px solid #d9dee5;border-radius:8px;margin-bottom:18px;overflow:auto}}
.panel h2{{font-size:18px;margin:16px 18px 4px}}
.summary{{display:flex;gap:12px;flex-wrap:wrap;margin-top:10px}}
.pill{{background:#263746;color:white;border-radius:999px;padding:5px 10px;font-size:13px}}
svg{{width:100%;min-width:880px;height:auto;display:block}}
.edge-label{{font-size:13px;font-weight:700;text-anchor:middle;paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}}
.node-class{{font-size:16px;font-weight:700;text-anchor:middle;fill:#14212b}}
.node-id{{font-size:12px;text-anchor:middle;fill:#344554}}
.node-relation{{font-size:11px;text-anchor:middle;fill:#52616f}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{border-top:1px solid #e2e6eb;padding:8px 10px;text-align:left;white-space:nowrap}}
th{{background:#f0f3f6;font-weight:700}}
.badge{{border-radius:999px;padding:3px 8px;color:white;font-size:12px;font-weight:700}}
.badge.on{{background:#546e7a}}
.badge.belong{{background:#ef6c00}}
.badge.inside{{background:#2e7d32}}
.legend{{display:flex;gap:10px;flex-wrap:wrap;padding:12px 18px 16px}}
.swatch{{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:5px;vertical-align:-2px;border:1px solid #607080}}
</style>
</head>
<body>
<header>
  <h1>DREAM Scene Graph</h1>
  <div class="summary">
    <span class="pill">nodes: {len(graph.nodes)}</span>
    <span class="pill">edges: {len(graph.edges)}</span>
    <span class="pill">root: {html.escape(graph.root_id)}</span>
  </div>
</header>
<main>
  <section class="panel">
    <h2>关系树</h2>
    <div class="legend">
      <span><span class="swatch" style="background:#dddddd"></span>floor</span>
      <span><span class="swatch" style="background:#9fc5e8"></span>object</span>
      <span><span class="swatch" style="background:#f6b26b"></span>part</span>
      <span><span class="swatch" style="background:#b6d7a8"></span>inside child</span>
    </div>
    {''.join(svg_parts)}
  </section>
  <section class="panel">
    <h2>关系边</h2>
    <table>
      <thead><tr><th>child id</th><th>child class</th><th>relation</th><th>parent id</th><th>parent class</th><th>confidence</th></tr></thead>
      <tbody>
      {''.join(relation_rows)}
      </tbody>
    </table>
  </section>
</main>
</body>
</html>
"""
    output_path.write_text(page, encoding="utf-8")
    return output_path


def _color_for_object(object_id: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(object_id.encode("utf-8")).digest()
    return 60 + digest[0] % 170, 60 + digest[1] % 170, 60 + digest[2] % 170


def _rgb_css(color: tuple[int, int, int]) -> str:
    return f"rgb({color[0]},{color[1]},{color[2]})"


def write_spatial_html(
    graph: DreamSceneGraph,
    objects: list[DreamSceneObject],
    path: str | Path,
    max_points: int = 80000,
) -> Path | None:
    try:
        import plotly.graph_objects as go
    except Exception:
        return None

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    point_budget = max_points if max_points > 0 else 0
    object_budget = max(1, point_budget // max(len(objects), 1)) if point_budget else 0
    rng = np.random.default_rng(0)
    for obj in objects:
        points = obj.points
        if points.size == 0:
            continue
        if object_budget and points.shape[0] > object_budget:
            indices = rng.choice(points.shape[0], size=object_budget, replace=False)
            points = points[indices]
        color = _rgb_css(_color_for_object(obj.object_id))
        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                name=f"{obj.object_id} ({obj.class_name})",
                marker=dict(size=2.4, color=color, opacity=0.62),
                hovertemplate=(
                    f"{obj.object_id}<br>{obj.class_name}<br>"
                    "x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[obj.center[0]],
                y=[obj.center[1]],
                z=[obj.center[2]],
                mode="markers+text",
                name=f"{obj.object_id} center",
                marker=dict(size=7, color=color, symbol="diamond"),
                text=[obj.object_id],
                textposition="top center",
                showlegend=False,
                hovertemplate=f"{obj.object_id} center<extra></extra>",
            )
        )

    centers = {
        obj.object_id: obj.center
        for obj in objects
    }
    for edge in graph.edges:
        child_center = centers.get(edge.child_id)
        parent_center = centers.get(edge.parent_id)
        if child_center is None:
            continue
        if parent_center is None:
            parent_node = graph.nodes.get(edge.parent_id)
            if parent_node is None:
                continue
            parent_center = parent_node.center
        color = _edge_color(edge.relation)
        fig.add_trace(
            go.Scatter3d(
                x=[parent_center[0], child_center[0]],
                y=[parent_center[1], child_center[1]],
                z=[parent_center[2], child_center[2]],
                mode="lines",
                name=f"{edge.relation}: {edge.parent_id}->{edge.child_id}",
                line=dict(color=color, width=6),
                hovertemplate=(
                    f"{edge.child_id} --{edge.relation}--> {edge.parent_id}<br>"
                    f"confidence={edge.confidence:.3f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="DREAM Scene Graph Spatial Check",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, b=0, t=48),
    )
    fig.write_html(
        output_path,
        include_plotlyjs=True,
        full_html=True,
        config={"scrollZoom": True, "displaylogo": False},
    )
    return output_path


def write_objects_ply(
    objects: list[DreamSceneObject],
    path: str | Path,
    max_points: int = 200000,
) -> int:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[float, float, float, int, int, int]] = []
    for obj in objects:
        points = obj.points
        if points.size == 0:
            continue
        color = _color_for_object(obj.object_id)
        if max_points > 0 and len(rows) + points.shape[0] > max_points:
            remain = max(max_points - len(rows), 0)
            if remain <= 0:
                break
            rng = np.random.default_rng(0)
            indices = rng.choice(np.arange(points.shape[0]), size=min(remain, points.shape[0]), replace=False)
            points = points[indices]
        for point in points:
            rows.append((float(point[0]), float(point[1]), float(point[2]), *color))
    with output_path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(rows)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for row in rows:
            f.write(f"{row[0]} {row[1]} {row[2]} {row[3]} {row[4]} {row[5]}\n")
    return len(rows)


def write_visualizations(
    output_dir: str | Path,
    graph: DreamSceneGraph,
    objects: list[DreamSceneObject],
    *,
    render_png: bool = True,
    write_ply: bool = True,
    max_ply_points: int = 200000,
) -> dict[str, str | int | None]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dot_path = write_graph_dot(graph, output / "scene_graph.dot")
    html_path = write_graph_html(graph, output / "scene_graph.html")
    png_path = render_dot_to_png(dot_path, output / "scene_graph.png") if render_png else None
    spatial_html_path = write_spatial_html(
        graph,
        objects,
        output / "scene_graph_spatial.html",
        max_points=max_ply_points,
    )
    ply_points = 0
    ply_path: Path | None = None
    if write_ply:
        ply_path = output / "debug_objects.ply"
        ply_points = write_objects_ply(objects, ply_path, max_points=max_ply_points)
    return {
        "scene_graph_dot": str(dot_path),
        "scene_graph_html": str(html_path),
        "scene_graph_png": str(png_path) if png_path is not None else None,
        "scene_graph_spatial_html": str(spatial_html_path) if spatial_html_path is not None else None,
        "debug_objects_ply": str(ply_path) if ply_path is not None else None,
        "debug_objects_ply_points": ply_points,
    }
