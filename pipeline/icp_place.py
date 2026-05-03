"""ICP placement: source object meshes → target per-object pointclouds (Sim3).

Recipe (per object):
  0. Pre-rotate source mesh: Hy3D's +Y up → DA3 table-plane normal.
  1. Filter outlier target points (2.5–97.5 percentile bbox).
  2. Coarse: median centroids + bbox-diagonal-ratio uniform scale.
  3. Fine: trimesh.registration.icp(scale=False) — rigid only. (scale=True
     causes the source mesh to collapse into the densest target cluster.)

CLI usage:
    python -m pipeline.icp_place <targets_dir> <out_dir> \\
        --pair laptop=path/to/laptop_mesh.glb \\
        --pair water_bottle=path/to/bottle_mesh.glb ...
        --table-plane <da3_dir>/exports/npz/results.npz <table_masks_dir>

Outputs:
    out_dir/placed_<slug>.glb         each source mesh transformed into DA3 frame
    out_dir/transforms.json           4×4 Sim3 per object
    out_dir/table_plane.json          {n, d}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from pipeline._utils import (
    ransac_plane, rotation_align, robust_bbox, filter_outliers,
    w2c_to_c2w, back_project_frame,
)


def fit_table_plane(npz_path: Path, table_masks_dir: Path,
                    targets_dir: Path | None = None,
                    n_frames: int = 32):
    """RANSAC plane fit on table-mask × pts3d (subsampled). Sign-flip so
    object centroids are on +n side (using any per-object .ply if available)."""
    d = np.load(str(npz_path), allow_pickle=True)
    depth = d["depth"]; intr = d["intrinsics"]; ext_w2c = d["extrinsics"]
    H, W = depth.shape[1:]
    pts_all = []
    mps = sorted(Path(table_masks_dir).glob("*.png"))[:n_frames]
    for mp in mps:
        fi = int(mp.stem)
        if fi >= len(depth): continue
        m = np.asarray(Image.open(mp).convert("L")) > 127
        if m.shape != (H, W):
            m = (np.asarray(Image.fromarray(m.astype(np.uint8) * 255)
                            .resize((W, H), Image.NEAREST)) > 127)
        c2w = w2c_to_c2w(ext_w2c[fi])
        pts_w, valid = back_project_frame(depth[fi], intr[fi], c2w, m)
        if valid.any():
            pts_all.append(pts_w[valid])
    pts = np.concatenate(pts_all, 0)
    if len(pts) > 200_000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 200_000, replace=False)]
    n, d_, _ = ransac_plane(pts, n_iters=400, thr=0.015)

    # Sign-flip so a sample object's centroid is on +n side
    if targets_dir is not None:
        any_ply = next(iter(sorted(Path(targets_dir).glob("*.ply"))), None)
        if any_ply is not None:
            obj_centroid = np.asarray(trimesh.load(str(any_ply), process=False).vertices).mean(0)
            if (obj_centroid @ n + d_) < 0:
                n = -n; d_ = -d_
    return n.astype(np.float64), float(d_)


def coarse_align(src_pts: np.ndarray, tgt_pts: np.ndarray):
    cs = np.median(src_pts, 0); ct = np.median(tgt_pts, 0)
    s_lo, s_hi = robust_bbox(src_pts); t_lo, t_hi = robust_bbox(tgt_pts)
    s = float(np.linalg.norm(t_hi - t_lo)) / max(float(np.linalg.norm(s_hi - s_lo)), 1e-9)
    T = np.eye(4); T[:3, :3] = s * np.eye(3); T[:3, 3] = ct - s * cs
    return T, (T[:3, :3] @ src_pts.T).T + T[:3, 3]


def icp_place_one(target_ply: Path, source_mesh: Path, n_table: np.ndarray,
                  *, n_sample: int = 8000):
    """Returns (T_full 4×4, scale, cost)."""
    tgt_pts_raw = np.asarray(trimesh.load(str(target_ply), process=False).vertices,
                             dtype=np.float64)
    tgt_pts = filter_outliers(tgt_pts_raw, lo_p=2.5, hi_p=97.5)

    src_mesh = trimesh.load(str(source_mesh), force="mesh", process=False)
    src_pts, _ = src_mesh.sample(n_sample, return_index=True)
    src_pts = np.asarray(src_pts, dtype=np.float64)

    R_init = rotation_align(np.array([0.0, 1.0, 0.0]), n_table)
    T_init = np.eye(4); T_init[:3, :3] = R_init
    src_rot = (R_init @ src_pts.T).T

    T_coarse, src_coarse = coarse_align(src_rot, tgt_pts)
    T_fine, _, cost = trimesh.registration.icp(
        src_coarse, tgt_pts, max_iterations=50, scale=False)
    T_full = T_fine @ T_coarse @ T_init
    s = float(np.linalg.det(T_full[:3, :3]) ** (1.0 / 3.0))
    return T_full, s, float(cost), src_mesh


def icp_place_all(targets_dir: Path, mesh_map: dict[str, Path],
                  out_dir: Path, *, n_table: np.ndarray, d_table: float):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    transforms = {}
    for slug, mesh_path in mesh_map.items():
        target_ply = Path(targets_dir) / f"{slug}.ply"
        if not target_ply.exists():
            print(f"  [skip] {slug}: missing {target_ply}")
            continue
        if not Path(mesh_path).exists():
            print(f"  [skip] {slug}: missing {mesh_path}")
            continue
        T_full, s, cost, src_mesh = icp_place_one(target_ply, mesh_path, n_table)
        placed = src_mesh.copy(); placed.apply_transform(T_full)
        out_p = out_dir / f"placed_{slug}.glb"
        placed.export(str(out_p))
        transforms[slug] = {"T": T_full.tolist(), "scale": s, "icp_cost": cost,
                            "source": str(mesh_path)}
        print(f"  [ok] {slug:<16}  scale={s:.4f}  cost={cost:.6f}  → {out_p.name}")
    (out_dir / "transforms.json").write_text(json.dumps(transforms, indent=2))
    (out_dir / "table_plane.json").write_text(json.dumps(
        {"n": n_table.tolist(), "d": d_table}, indent=2))


def _parse_pair(s: str):
    slug, path = s.split("=", 1)
    return slug.strip(), Path(path.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--pair", type=_parse_pair, action="append", default=[],
                    required=True, help="slug=mesh_path")
    ap.add_argument("--npz", type=Path, required=True,
                    help="path to da3 npz (for table plane fit)")
    ap.add_argument("--table-masks", type=Path, required=True)
    args = ap.parse_args()

    n_table, d_table = fit_table_plane(args.npz, args.table_masks,
                                       targets_dir=args.targets_dir)
    print(f"[icp] n_table={n_table.round(4).tolist()}  d={d_table:.4f}")
    mesh_map = dict(args.pair)
    icp_place_all(args.targets_dir, mesh_map, args.out_dir,
                  n_table=n_table, d_table=d_table)


if __name__ == "__main__":
    main()
