"""Per-object 3D pointclouds: SAM mask × DA3 pts3d, aggregated across frames.

CLI usage (diorama-pipeline env):
    python -m pipeline.target_pcds <da3_dir> <masks_root> <out_dir> \\
        --slug laptop --slug water_bottle ...

Outputs:
    out_dir/<slug>.ply       per-object 3D pointcloud with photo RGB
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from pipeline._utils import back_project_frame, w2c_to_c2w


def extract_pcds(da3_dir: Path, masks_root: Path, out_dir: Path, *,
                 slugs: list[str], conf_percentile: float = 40.0):
    da3_dir = Path(da3_dir); masks_root = Path(masks_root); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = da3_dir / "exports/npz/results.npz"
    d = np.load(str(npz), allow_pickle=True)
    images = d["image"]; depth = d["depth"]; conf = d["conf"]
    intr = d["intrinsics"]; ext_w2c = d["extrinsics"]
    N, H, W = depth.shape
    print(f"[target] N={N}, HxW={H}x{W}")

    # Pre-compute c2w per frame
    c2w = np.stack([w2c_to_c2w(ext_w2c[i]) for i in range(N)])

    # Confidence threshold
    conf_thr = float(np.percentile(conf, conf_percentile))
    print(f"[target] conf p{conf_percentile} = {conf_thr:.3f}")

    # Per-object masks
    obj_masks = {}
    for s in slugs:
        md = masks_root / s / "masks"
        if not md.exists():
            print(f"  [warn] no masks at {md}")
            obj_masks[s] = {}; continue
        obj_masks[s] = {int(p.stem): np.asarray(Image.open(p).convert("L")) > 127
                        for p in sorted(md.glob("*.png"))}
        print(f"  {s:<16} {len(obj_masks[s])} masks")

    obj_pts: dict[str, list] = {s: [] for s in slugs}
    obj_cols: dict[str, list] = {s: [] for s in slugs}
    for i in range(N):
        pts_w, valid = back_project_frame(depth[i], intr[i], c2w[i],
                                          conf[i] >= conf_thr)
        # Build per-pixel labels (smaller mask area first → wins)
        masks_at_i = {}
        for s in slugs:
            m_full = obj_masks[s].get(i)
            if m_full is None:
                masks_at_i[s] = None; continue
            if m_full.shape != (H, W):
                m_full = (np.asarray(Image.fromarray(m_full.astype(np.uint8) * 255)
                                     .resize((W, H), Image.NEAREST)) > 127)
            masks_at_i[s] = m_full
        order = sorted(slugs, key=lambda s: int(masks_at_i.get(s).sum())
                       if masks_at_i.get(s) is not None else 0)
        label = np.full((H, W), -1, dtype=np.int32)
        for s in order:
            m = masks_at_i.get(s)
            if m is None: continue
            label[m & (label == -1)] = list(slugs).index(s)
        for oi, s in enumerate(slugs):
            keep = (label == oi) & valid
            if keep.any():
                obj_pts[s].append(pts_w[keep])
                obj_cols[s].append(images[i][keep])

    for s in slugs:
        if not obj_pts[s]:
            print(f"  [skip] {s}: no points")
            continue
        pts = np.concatenate(obj_pts[s], 0)
        cols = np.concatenate(obj_cols[s], 0)
        out = out_dir / f"{s}.ply"
        trimesh.PointCloud(vertices=pts, colors=cols).export(str(out))
        print(f"  {s:<16} {len(pts):>7,} pts → {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("masks_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--slug", type=str, action="append", default=[], required=True)
    ap.add_argument("--conf-percentile", type=float, default=40.0)
    args = ap.parse_args()
    extract_pcds(args.da3_dir, args.masks_root, args.out_dir,
                 slugs=args.slug, conf_percentile=args.conf_percentile)


if __name__ == "__main__":
    main()
