"""Eval metrics for comparing reconstruction methods against synthetic GT.

Functions:
    chamfer(pts_a, pts_b)              symmetric Chamfer (m, given m units)
    f_score(pts_a, pts_b, tau)         F-score @ threshold tau
    align_sim3(src, tgt, with_scale)   Sim3 ICP alignment (returns 4×4)
    silhouette_iou(pred_mask, gt_mask) standard IoU
    masked_ssim(pred_rgb, gt_rgb, mask) SSIM only over mask=True pixels
"""
from __future__ import annotations

import numpy as np
import torch
import trimesh

from scipy.spatial import cKDTree


# ─── 3D mesh metrics ──────────────────────────────────────────────────────
def chamfer(pts_a: np.ndarray, pts_b: np.ndarray) -> dict[str, float]:
    """Symmetric Chamfer Distance + per-side."""
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    tree_b = cKDTree(b); d_a_to_b, _ = tree_b.query(a, k=1)
    tree_a = cKDTree(a); d_b_to_a, _ = tree_a.query(b, k=1)
    return {
        "cd_sym": float(d_a_to_b.mean() + d_b_to_a.mean()),
        "cd_a_to_b": float(d_a_to_b.mean()),
        "cd_b_to_a": float(d_b_to_a.mean()),
        "cd_a_to_b_p95": float(np.percentile(d_a_to_b, 95)),
    }


def f_score(pts_a: np.ndarray, pts_b: np.ndarray, tau: float) -> float:
    """F-score @ threshold tau (m). Symmetric."""
    a = np.asarray(pts_a, dtype=np.float64); b = np.asarray(pts_b, dtype=np.float64)
    tree_b = cKDTree(b); d_a_to_b, _ = tree_b.query(a, k=1)
    tree_a = cKDTree(a); d_b_to_a, _ = tree_a.query(b, k=1)
    P = float((d_a_to_b < tau).mean())
    R = float((d_b_to_a < tau).mean())
    if P + R < 1e-9: return 0.0
    return 2 * P * R / (P + R)


def align_sim3(src: np.ndarray, tgt: np.ndarray, *, with_scale: bool = True,
               max_iter: int = 50) -> np.ndarray:
    """Sim3 ICP src → tgt. Returns 4×4 transform such that
       T @ [src; 1] ≈ [tgt; 1]."""
    T, _, _ = trimesh.registration.icp(np.asarray(src, dtype=np.float64),
                                       np.asarray(tgt, dtype=np.float64),
                                       max_iterations=max_iter, scale=with_scale)
    return T


def sample_mesh_surface(mesh: trimesh.Trimesh, n: int = 50_000) -> np.ndarray:
    """Surface samples (3,)-points (without normals)."""
    pts, _ = mesh.sample(n, return_index=True)
    return np.asarray(pts, dtype=np.float64)


def per_object_metrics(method_mesh: trimesh.Trimesh, gt_mesh: trimesh.Trimesh,
                       *, n_samples: int = 30_000,
                       f_taus_m: list[float] = (0.005, 0.01, 0.02)):
    """Sample both meshes, align method to GT via Sim3 ICP, compute CD + F-scores.
    Returns dict of metrics in METERS (mesh units)."""
    src = sample_mesh_surface(method_mesh, n=n_samples)
    tgt = sample_mesh_surface(gt_mesh, n=n_samples)
    # Coarse pre-align by centroid + bbox-diag scale (helps ICP escape local min)
    cs = src.mean(0); ct = tgt.mean(0)
    s_ext = src.max(0) - src.min(0); t_ext = tgt.max(0) - tgt.min(0)
    s = float(np.linalg.norm(t_ext)) / max(float(np.linalg.norm(s_ext)), 1e-9)
    src_pre = (src - cs) * s + ct
    T = align_sim3(src_pre, tgt, with_scale=True)
    src_aligned = trimesh.transformations.transform_points(src_pre, T)
    cd = chamfer(src_aligned, tgt)
    out = dict(cd, scale_used=s, sim3_det=float(np.linalg.det(T[:3, :3])))
    for tau in f_taus_m:
        out[f"fscore_{int(tau*1000)}mm"] = f_score(src_aligned, tgt, tau)
    return out


# ─── 2D image metrics ─────────────────────────────────────────────────────
def silhouette_iou(pred: np.ndarray, gt: np.ndarray, thr: int = 127) -> float:
    """IoU of binary masks. pred/gt: uint8, any shape."""
    p = (pred > thr); g = (gt > thr)
    inter = (p & g).sum(); union = (p | g).sum()
    return float(inter) / max(int(union), 1)


def masked_l1(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask: np.ndarray) -> float:
    """Mean per-pixel L1 distance over mask-True pixels (returns 0..255)."""
    m = (mask > 127)
    if not m.any(): return 0.0
    return float(np.abs(pred_rgb[m].astype(int) - gt_rgb[m].astype(int)).mean())


def masked_ssim(pred_rgb: np.ndarray, gt_rgb: np.ndarray,
                mask: np.ndarray) -> float:
    """SSIM averaged over mask region only. Falls back to skimage if available;
    otherwise a simple structural similarity calculation."""
    m = (mask > 127)
    if not m.any():
        return 0.0
    try:
        from skimage.metrics import structural_similarity as ssim
        # SSIM works on the whole image; we mask afterwards via mean over region
        ssim_full, ssim_map = ssim(gt_rgb, pred_rgb, channel_axis=-1, data_range=255,
                                   full=True, gaussian_weights=True, sigma=1.5)
        # ssim_map shape (H, W, 3). Average over channels.
        ssim_per_pix = ssim_map.mean(axis=-1)
        return float(ssim_per_pix[m].mean())
    except ImportError:
        # Crude fallback: 1 - normalized L1
        return 1.0 - masked_l1(pred_rgb, gt_rgb, mask) / 255.0
