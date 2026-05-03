"""Finalize: rotate scene gravity-up, crop bg mesh to tabletop region via
connected components, lift each placed object 4mm above the table top.

CLI usage:
    python -m pipeline.finalize <bg_mesh.glb> <placed_dir> <out_dir> \\
        --table-plane-json <icp_dir>/table_plane.json

Outputs:
    out_dir/scene_final.glb         bg (cropped) + placed objects, gravity-aligned
    out_dir/placed_<slug>_final.glb each object after rotation + lift
    out_dir/transform.json          R_world, table-top offset, per-object lift
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from pipeline._utils import rotation_align


# Tabletop crop tunables
TABLE_THICKNESS = 0.05      # below table top
TABLE_HEIGHT_ABOVE = 0.50   # above table top
TABLE_HORIZ_MARGIN = 0.10
CLEARANCE = 0.004


def _connected_components(faces: np.ndarray, n_verts: int) -> np.ndarray:
    parent = np.arange(n_verts, dtype=np.int64)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
        ra, rb = find(a), find(c)
        if ra != rb: parent[ra] = rb
    return np.array([find(i) for i in range(n_verts)], dtype=np.int64)


def crop_bg_to_tabletop(bg_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Connected-component crop: keep components whose vertices touch a 3D
    table region. Assumes bg_mesh is already rotated so table is at z≈0."""
    V = np.asarray(bg_mesh.vertices); F = np.asarray(bg_mesh.faces)
    near_top = (V[:, 2] > -0.02) & (V[:, 2] < 0.02)
    if not near_top.any():
        print("  [crop] no vertices near z=0; skipping")
        return bg_mesh
    x_lo, x_hi = np.percentile(V[near_top, 0], [5, 95])
    y_lo, y_hi = np.percentile(V[near_top, 1], [5, 95])
    x_lo -= TABLE_HORIZ_MARGIN; x_hi += TABLE_HORIZ_MARGIN
    y_lo -= TABLE_HORIZ_MARGIN; y_hi += TABLE_HORIZ_MARGIN

    in_region = ((V[:, 0] >= x_lo) & (V[:, 0] <= x_hi)
                 & (V[:, 1] >= y_lo) & (V[:, 1] <= y_hi)
                 & (V[:, 2] >= -TABLE_THICKNESS) & (V[:, 2] <= TABLE_HEIGHT_ABOVE))
    print(f"  [crop] table region xy=[{x_lo:.2f},{x_hi:.2f}]×[{y_lo:.2f},{y_hi:.2f}]  "
          f"z=[{-TABLE_THICKNESS:.2f},{TABLE_HEIGHT_ABOVE:.2f}]")

    roots = _connected_components(F, len(V))
    keep_root = set()
    for r in np.unique(roots):
        mask = roots == r
        if in_region[mask].any():
            keep_root.add(int(r))
    keep = np.array([int(r) in keep_root for r in roots])
    fkeep = keep[F].all(axis=1)
    F_new = F[fkeep]
    new_idx = -np.ones(len(V), dtype=np.int64)
    new_idx[keep] = np.arange(int(keep.sum()))
    F_new = new_idx[F_new]
    V_new = V[keep]
    cols = None
    if hasattr(bg_mesh.visual, "vertex_colors"):
        cols = np.asarray(bg_mesh.visual.vertex_colors)[keep]
    print(f"  [crop] kept {len(keep_root)} components — V {len(V):,}→{len(V_new):,}, "
          f"F {len(F):,}→{len(F_new):,}")
    return trimesh.Trimesh(vertices=V_new, faces=F_new, vertex_colors=cols, process=False)


def detect_table_top_z(V: np.ndarray) -> float:
    """Mode of bg z values in central horizontal region — densest horizontal
    layer = actual table surface. Robust to noise above/below."""
    cx, cy = float(np.median(V[:, 0])), float(np.median(V[:, 1]))
    near = (np.abs(V[:, 0] - cx) < 0.5) & (np.abs(V[:, 1] - cy) < 0.5)
    z = V[near, 2]; z = z[(z > -0.05) & (z < 0.15)]
    if len(z) < 10:
        return 0.0
    hist, edges = np.histogram(z, bins=200)
    pi = int(np.argmax(hist))
    return float((edges[pi] + edges[pi + 1]) / 2)


def finalize(bg_mesh_path: Path, placed_dir: Path, out_dir: Path, *,
             n_table: np.ndarray, d_table: float):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Rotation aligning table normal → +Z
    R_world = rotation_align(n_table, np.array([0.0, 0.0, 1.0]))
    z_after = float((R_world @ (-d_table * n_table))[2])
    T_world = np.eye(4); T_world[:3, :3] = R_world; T_world[2, 3] = -z_after
    print(f"[finalize] R_world set (table normal → +Z); fitted plane → z=0")

    # Apply to bg mesh
    bg_mesh = trimesh.load(str(bg_mesh_path), force="mesh", process=False)
    bg_mesh.apply_transform(T_world)

    # Detect actual table top + shift down so it lands at z=0
    z_top = detect_table_top_z(np.asarray(bg_mesh.vertices))
    print(f"[finalize] actual table top above fitted plane = {z_top:.4f}m")
    bg_mesh.apply_translation([0, 0, -z_top])
    T_world[2, 3] -= z_top

    # CC-based crop to tabletop region
    print(f"[finalize] cropping bg to tabletop")
    bg_mesh = crop_bg_to_tabletop(bg_mesh)

    # Compose scene
    scene = trimesh.Scene()
    scene.add_geometry(bg_mesh, node_name="bg")
    placement_meta = {}
    for placed_glb in sorted(Path(placed_dir).glob("placed_*.glb")):
        slug = placed_glb.stem.replace("placed_", "")
        m = trimesh.load(str(placed_glb), force="mesh", process=False)
        m.apply_transform(T_world)
        v = np.asarray(m.vertices)
        zmin = float(np.percentile(v[:, 2], 2.5))
        lift = max(0.0, CLEARANCE - zmin)
        if lift > 0:
            T_lift = np.eye(4); T_lift[2, 3] = lift
            m.apply_transform(T_lift)
        m.export(str(out_dir / f"placed_{slug}_final.glb"))
        scene.add_geometry(m, node_name=slug)
        v2 = np.asarray(m.vertices)
        placement_meta[slug] = {"lift_z": lift, "z_min": float(v2[:, 2].min()),
                                "z_max": float(v2[:, 2].max())}
        print(f"  [obj] {slug:<16}  zmin(orig)={zmin:.4f} → lifted {lift:.4f}m  "
              f"final z=[{v2[:,2].min():.3f},{v2[:,2].max():.3f}]")

    out = out_dir / "scene_final.glb"
    scene.export(str(out))
    (out_dir / "transform.json").write_text(json.dumps({
        "R_world": R_world.tolist(),
        "n_table": n_table.tolist(), "d_table": d_table,
        "z_table_top_above_fit": z_top,
        "objects": placement_meta,
    }, indent=2))
    print(f"\n[finalize] wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bg_mesh", type=Path)
    ap.add_argument("placed_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--table-plane-json", type=Path, required=True)
    args = ap.parse_args()
    plane = json.loads(args.table_plane_json.read_text())
    n_table = np.asarray(plane["n"]); d_table = float(plane["d"])
    finalize(args.bg_mesh, args.placed_dir, args.out_dir,
             n_table=n_table, d_table=d_table)


if __name__ == "__main__":
    main()
