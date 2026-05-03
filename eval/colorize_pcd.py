"""Sanity overlay: DA3 point cloud colored by SAM2-mask category.

For each DA3 frame, back-projects depth → world points, classifies each pixel
by its SAM mask (object > table > bg), and colors accordingly. Concatenates
all frames into one big point cloud and writes a PLY (renders fine in any
3D viewer; smaller than GLB for points).

Categories / colors:
    laptop  → blue
    mug     → green
    hammer  → red
    table   → tan
    bg      → white

Usage:
    python -m eval.colorize_pcd <da3_dir> <masks_dir> <out_ply> \\
        --slug laptop=blue --slug mug=green --slug hammer=red \\
        [--conf-pct 40] [--every 2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from pipeline._utils import back_project_frame, w2c_to_c2w

COLORS = {
    "blue":   (60, 110, 220),
    "green":  (60, 180, 80),
    "red":    (220, 70, 70),
    "yellow": (230, 200, 60),
    "purple": (170, 80, 200),
    "table":  (200, 180, 130),
    "bg":     (245, 245, 245),
}


def load_resized_mask(p: Path, hw: tuple[int, int]) -> np.ndarray:
    H, W = hw
    m = Image.open(str(p)).convert("L").resize((W, H), Image.NEAREST)
    return np.asarray(m, dtype=np.uint8) > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("masks_dir", type=Path)
    ap.add_argument("out_ply", type=Path)
    ap.add_argument("--slug", action="append", required=True,
                    help="slug=color  (object slugs in priority order)")
    ap.add_argument("--table-slug", default="table")
    ap.add_argument("--conf-pct", type=float, default=40.0,
                    help="drop pixels with confidence below this percentile")
    ap.add_argument("--every", type=int, default=1,
                    help="subsample 1-of-every-N pixels (per frame, 2D stride)")
    ap.add_argument("--bg-every", type=int, default=1,
                    help="extra stride applied only to bg-colored points")
    ap.add_argument("--tri-size", type=float, default=0.003,
                    help="triangle side (m) for each point's visible quad")
    ap.add_argument("--num-max-points", type=int, default=1_000_000,
                    help="cap output point count via random subsample (DA3 default 1M)")
    args = ap.parse_args()

    pairs = []
    for s in args.slug:
        slug, color = s.split("=", 1)
        pairs.append((slug, COLORS[color]))

    npz = np.load(str(args.da3_dir / "exports/npz/results.npz"))
    depths = npz["depth"]; conf = npz["conf"]
    K = npz["intrinsics"]; ext_w2c = npz["extrinsics"]
    N, H, W = depths.shape
    print(f"[da3] {N} frames at {W}x{H}")

    # Pre-compute c2w
    c2ws = np.stack([w2c_to_c2w(ext_w2c[i]) for i in range(N)])

    all_pts = []
    all_cols = []
    for i in range(N):
        # Conf-percentile filter per frame (matches DA3's scene.glb default)
        c = conf[i]
        thr = float(np.percentile(c[np.isfinite(c)], args.conf_pct))
        conf_ok = c >= thr
        pts_w, valid = back_project_frame(depths[i], K[i], c2ws[i], valid=conf_ok)
        # Resize each mask to DA3's frame size
        mask_imgs = {}
        for slug, _ in pairs:
            p = args.masks_dir / slug / "masks" / f"{i:06d}.png"
            if p.exists():
                mask_imgs[slug] = load_resized_mask(p, (H, W))
        table_p = args.masks_dir / args.table_slug / "masks" / f"{i:06d}.png"
        table_mask = load_resized_mask(table_p, (H, W)) if table_p.exists() else np.zeros((H, W), dtype=bool)

        # Per-pixel category (object > table > bg). Stride to thin the cloud.
        s = args.every
        H2, W2 = H // s, W // s
        idx_v = np.arange(0, H, s)[:H2]
        idx_u = np.arange(0, W, s)[:W2]
        vv, uu = np.meshgrid(idx_v, idx_u, indexing="ij")
        sub_valid = valid[vv, uu]
        sub_pts = pts_w[vv, uu]

        # Build a (H2, W2, 3) color buffer; default = bg.
        color_grid = np.tile(np.array(COLORS["bg"], dtype=np.uint8), (H2, W2, 1))
        if table_mask.any():
            color_grid[table_mask[vv, uu]] = COLORS["table"]
        # Objects last → highest priority
        for slug, color in pairs:
            if slug in mask_imgs and mask_imgs[slug].any():
                color_grid[mask_imgs[slug][vv, uu]] = color

        all_pts.append(sub_pts[sub_valid])
        all_cols.append(color_grid[sub_valid])

    pts = np.concatenate(all_pts, axis=0)
    cols = np.concatenate(all_cols, axis=0)
    bg_color = np.array(COLORS["bg"], dtype=np.uint8)
    is_bg = (cols == bg_color).all(axis=1)
    if args.bg_every > 1 and is_bg.any():
        keep = np.ones(len(pts), dtype=bool)
        bg_idx = np.where(is_bg)[0]
        drop = bg_idx[np.arange(len(bg_idx)) % args.bg_every != 0]
        keep[drop] = False
        pts = pts[keep]; cols = cols[keep]
    # DA3-style global random subsample: thins each per-frame "layer" so
    # multi-frame depth disagreement visually blends instead of stacking.
    if args.num_max_points and len(pts) > args.num_max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pts), args.num_max_points, replace=False)
        pts = pts[idx]; cols = cols[idx]
    print(f"[total] {len(pts):,} points after subsample")

    rgba = np.concatenate(
        [cols, 255 * np.ones((len(cols), 1), dtype=np.uint8)], axis=1)
    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    # GLB doesn't natively store unstructured points — emit a tiny-triangle
    # mesh per point so vertex colors render as visible dots.
    tri = float(args.tri_size)
    offs = np.array([[0, 0, 0], [tri, 0, 0], [0, tri, 0]], dtype=np.float32)
    verts = (pts[:, None, :] + offs[None, :, :]).reshape(-1, 3).astype(np.float32)
    faces = np.arange(3 * len(pts), dtype=np.int64).reshape(len(pts), 3)
    vcols = np.repeat(rgba, 3, axis=0).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcols, process=False)
    mesh.export(str(args.out_ply))
    print(f"[done] wrote {args.out_ply} ({args.out_ply.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
