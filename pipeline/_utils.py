"""Shared helpers: projection, RANSAC plane, rotation alignment, robust bbox."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CONDA_PIPELINE = "/work/zehua/.conda/envs/diorama-pipeline/bin/python"
CONDA_HY3D = "/work/zehua/.conda/envs/diorama/bin/python"

PROJECT_ROOT = Path("/work/zehua/dev/diorama/diorama")
THIRD_PARTY = PROJECT_ROOT / "third_party"


# ─── Camera projection ─────────────────────────────────────────────────────
def back_project_frame(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray,
                       valid: np.ndarray | None = None):
    """depth (H,W) + K (3,3) + c2w (4,4) → (H,W,3) world points + valid mask."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Xc = (u - cx) * depth / fx
    Yc = (v - cy) * depth / fy
    pts_c = np.stack([Xc, Yc, depth], axis=-1)
    R = c2w[:3, :3]; t = c2w[:3, 3]
    pts_w = pts_c @ R.T + t
    if valid is None:
        valid = np.isfinite(depth) & (depth > 0.05)
    else:
        valid = valid & (depth > 0.05) & np.isfinite(depth)
    return pts_w, valid


def w2c_to_c2w(ext_w2c_3x4: np.ndarray) -> np.ndarray:
    """(3,4) world-to-camera → (4,4) camera-to-world."""
    M = np.eye(4); M[:3, :4] = ext_w2c_3x4
    return np.linalg.inv(M)


# ─── Plane fitting + alignment ─────────────────────────────────────────────
def ransac_plane(pts: np.ndarray, n_iters: int = 400, thr: float = 0.015,
                 rng_seed: int = 0):
    """Plane n·x + d = 0. Returns (n unit, d, inlier_mask). Refits on inliers
    via SVD."""
    rng = np.random.default_rng(rng_seed)
    best_in = np.zeros(len(pts), bool); best_n = None; best_d = None
    for _ in range(n_iters):
        ix = rng.choice(len(pts), 3, replace=False)
        p1, p2, p3 = pts[ix]
        n = np.cross(p2 - p1, p3 - p1); nn = np.linalg.norm(n)
        if nn < 1e-8: continue
        n = n / nn; d = -n @ p1
        dist = np.abs(pts @ n + d)
        inl = dist < thr
        if inl.sum() > best_in.sum():
            best_in = inl; best_n = n; best_d = d
    inl = pts[best_in]
    cen = inl.mean(0)
    _, _, Vt = np.linalg.svd(inl - cen, full_matrices=False)
    n = Vt[-1]; n = n / np.linalg.norm(n); d = -n @ cen
    return n.astype(np.float64), float(d), best_in


def rotation_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rodrigues: rotation taking unit a → unit b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
    if s < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


# ─── Robust bbox ──────────────────────────────────────────────────────────
def robust_bbox(pts: np.ndarray, lo_p: float = 2.5, hi_p: float = 97.5):
    return np.percentile(pts, lo_p, axis=0), np.percentile(pts, hi_p, axis=0)


def filter_outliers(pts: np.ndarray, lo_p: float = 2.5, hi_p: float = 97.5):
    lo, hi = robust_bbox(pts, lo_p, hi_p)
    keep = ((pts >= lo) & (pts <= hi)).all(axis=1)
    return pts[keep]
