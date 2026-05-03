"""Sanity render: project the DA3 world point cloud back through each frame's
estimated camera pose, side-by-side with the original input frame.

If DA3's per-frame extrinsics are consistent, the rerendered cloud should
match the GT input image (objects in the right screen positions, not warped).
Discrepancies localize the pose drift problem (or rule it out).

CLI:
    python -m eval.render_back_compare <da3_dir> <out_dir> [--stride 3]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def back_project_all(npz, conf_pct: float = 40.0):
    images = npz["image"]; depth = npz["depth"]; conf = npz["conf"]
    K = npz["intrinsics"]; ext = npz["extrinsics"]
    N, H, W = depth.shape
    thr = float(np.percentile(conf[np.isfinite(conf)], conf_pct))
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    all_pts, all_col = [], []
    for i in range(N):
        d = depth[i]; valid = (conf[i] >= thr) & np.isfinite(d) & (d > 0.05)
        fx, fy, cx, cy = K[i, 0, 0], K[i, 1, 1], K[i, 0, 2], K[i, 1, 2]
        Xc = (u - cx) * d / fx; Yc = (v - cy) * d / fy
        pts_c = np.stack([Xc, Yc, d], axis=-1)
        # ext is w2c (3, 4); c2w = inv
        T = np.eye(4); T[:3, :4] = ext[i]
        c2w = np.linalg.inv(T)
        R, t = c2w[:3, :3], c2w[:3, 3]
        pts_w = pts_c.reshape(-1, 3) @ R.T + t
        col = images[i].reshape(-1, 3)
        all_pts.append(pts_w[valid.flatten()])
        all_col.append(col[valid.flatten()])
    return np.concatenate(all_pts), np.concatenate(all_col), (H, W)


def render_pcd(pts_w, colors, K, w2c, image_hw, bg=(220, 225, 230)):
    H, W = image_hw
    R = w2c[:3, :3]; t = w2c[:3, 3]
    pts_cam = pts_w @ R.T + t
    in_front = pts_cam[:, 2] > 0.05
    pts_cam = pts_cam[in_front]; cols = colors[in_front]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = (fx * pts_cam[:, 0] / pts_cam[:, 2] + cx)
    v = (fy * pts_cam[:, 1] / pts_cam[:, 2] + cy)
    z = pts_cam[:, 2]
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, c = u[in_img], v[in_img], z[in_img], cols[in_img]
    iu = u.astype(np.int32); iv = v.astype(np.int32)
    order = np.argsort(-z)  # far first → close overwrites
    iu, iv, c = iu[order], iv[order], c[order]
    img = np.full((H, W, 3), bg, dtype=np.uint8)
    img[iv, iu] = c
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--stride", type=int, default=3,
                    help="render every Nth frame (default 3 → ~21 frames)")
    ap.add_argument("--conf-pct", type=float, default=40.0)
    args = ap.parse_args()

    npz = np.load(str(args.da3_dir / "exports/npz/results.npz"))
    pts, cols, (H, W) = back_project_all(npz, args.conf_pct)
    print(f"[world] {len(pts):,} points")

    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    K = npz["intrinsics"]; ext = npz["extrinsics"]; images = npz["image"]
    N = len(images)

    for i in range(0, N, args.stride):
        T = np.eye(4); T[:3, :4] = ext[i]
        rendered = render_pcd(pts, cols, K[i], T, (H, W))
        gt = images[i]
        side = np.concatenate([gt, rendered], axis=1)  # (H, 2W, 3)
        Image.fromarray(side).save(out / f"frame_{i:04d}.png")
    print(f"[done] {((N + args.stride - 1) // args.stride)} side-by-side panels in {out}")


if __name__ == "__main__":
    main()
