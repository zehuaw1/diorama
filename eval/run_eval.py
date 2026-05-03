"""Eval driver: compares a reconstruction method's outputs to synthetic GT.

Usage:
    python -m eval.run_eval <gt_dir> <method_dir> <out_dir>
        --pair laptop=laptop_mesh.glb [--pair bottle=bottle.glb ...]
        --bg-mesh table.glb

Method outputs expected (in <method_dir>):
    <pair_value>           per-object placed mesh in some "method world" frame
    <bg-mesh>              method's bg mesh

This script:
    1. Aligns each method object mesh → corresponding GT object mesh via Sim3
       ICP, computes Chamfer + F-score @ {5, 10, 20} mm.
    2. Aligns method's WHOLE scene (objects + bg) into the GT world frame via
       Sim3 ICP (using all object centroids as anchors). Renders at every GT
       view; computes per-object silhouette IoU and per-view masked SSIM.
    3. Plots: IoU vs azimuth offset from input view; saves plots + table CSV.

Outputs:
    out_dir/per_object_metrics.json     CD + F-scores per object
    out_dir/per_view_metrics.csv        IoU + SSIM per view per object
    out_dir/iou_vs_azimuth.png          headline plot
    out_dir/aligned/<slug>.glb          method mesh after Sim3 alignment to GT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from PIL import Image

from eval.metrics import (
    per_object_metrics, silhouette_iou, masked_ssim, align_sim3,
)
from eval.synth_scene import render_scene, trimesh_to_pt3d, make_camera

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_cameras(gt_dir: Path):
    cams = json.loads((gt_dir / "cameras.json").read_text())
    K = np.asarray(cams["K_intrinsics"]); H, W = cams["image_size"]
    poses = np.stack([np.asarray(v["c2w"]) for v in cams["views"]])
    return K, (H, W), poses, cams


def _whole_scene_alignment(method_meshes: dict[str, trimesh.Trimesh],
                           gt_meshes: dict[str, trimesh.Trimesh]) -> np.ndarray:
    """Sim3 fitting ALL of method's objects to GT, jointly.
    Concatenate per-object centroids as anchor pairs + sample some surface
    points as additional ICP support. Returns 4×4 transform."""
    src_pts, tgt_pts = [], []
    for slug, m in method_meshes.items():
        if slug not in gt_meshes:
            continue
        # Use centroid + a few surface samples as anchors
        s = m.sample(500, return_index=True)[0]
        t = gt_meshes[slug].sample(500, return_index=True)[0]
        src_pts.append(s); tgt_pts.append(t)
    if not src_pts:
        raise ValueError("no overlapping objects for alignment")
    src = np.vstack(src_pts); tgt = np.vstack(tgt_pts)
    # Coarse: centroid + bbox-diag scale
    cs = src.mean(0); ct = tgt.mean(0)
    s_ext = src.max(0) - src.min(0); t_ext = tgt.max(0) - tgt.min(0)
    s = float(np.linalg.norm(t_ext)) / max(float(np.linalg.norm(s_ext)), 1e-9)
    src_pre = (src - cs) * s + ct
    T_fine = align_sim3(src_pre, tgt, with_scale=True)
    # Compose: x_gt = T_fine @ ((x_src - cs)*s + ct)
    # Build single 4×4
    T_pre = np.eye(4); T_pre[:3, :3] = s * np.eye(3); T_pre[:3, 3] = ct - s * cs
    return T_fine @ T_pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt_dir", type=Path)
    ap.add_argument("method_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--pair", action="append", required=True,
                    help="slug=mesh_filename (relative to method_dir)")
    ap.add_argument("--bg-mesh", type=str, required=True,
                    help="bg mesh filename in method_dir")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "aligned").mkdir(exist_ok=True)

    pairs = dict(p.split("=", 1) for p in args.pair)

    # Load GT
    gt_meshes = {}
    for slug in pairs:
        gt_path = args.gt_dir / f"gt_meshes/{slug}.glb"
        gt_meshes[slug] = trimesh.load(str(gt_path), force="mesh", process=False)
    gt_table = trimesh.load(str(args.gt_dir / "gt_meshes/table.glb"), force="mesh", process=False)
    K, (H, W), poses, _ = _load_cameras(args.gt_dir)
    print(f"[gt] {len(gt_meshes)} objects + table; {len(poses)} held-out views @ {W}x{H}")

    # Load method
    method_meshes = {}
    for slug, fname in pairs.items():
        p = args.method_dir / fname
        if not p.exists():
            print(f"[warn] missing {p}; skipping {slug}")
            continue
        method_meshes[slug] = trimesh.load(str(p), force="mesh", process=False)
    method_bg = trimesh.load(str(args.method_dir / args.bg_mesh), force="mesh", process=False)
    print(f"[method] {len(method_meshes)} objects + bg loaded")

    # ─── (1) Per-object 3D metrics: CD, F-score ────────────────────────
    print("\n=== (1) Per-object 3D metrics (CD + F-score) ===")
    per_obj = {}
    for slug in method_meshes:
        if slug not in gt_meshes:
            continue
        m = per_object_metrics(method_meshes[slug], gt_meshes[slug])
        per_obj[slug] = m
        print(f"  {slug:<12}  CD={m['cd_sym']*1000:.2f}mm  "
              f"F@5mm={m['fscore_5mm']:.3f}  F@10mm={m['fscore_10mm']:.3f}")
    (out / "per_object_metrics.json").write_text(json.dumps(per_obj, indent=2))

    # ─── (2) Whole-scene alignment for rendering ───────────────────────
    print("\n=== (2) Whole-scene Sim3 alignment ===")
    T_align = _whole_scene_alignment(method_meshes, gt_meshes)
    s_align = float(np.linalg.det(T_align[:3, :3]) ** (1.0 / 3))
    print(f"  scene scale {s_align:.4f}; t={T_align[:3, 3].round(3).tolist()}")

    aligned_meshes = {}
    for slug, m in method_meshes.items():
        am = m.copy(); am.apply_transform(T_align)
        am.export(str(out / f"aligned/{slug}.glb"))
        aligned_meshes[slug] = am
    bg_aligned = method_bg.copy(); bg_aligned.apply_transform(T_align)
    bg_aligned.export(str(out / "aligned/bg.glb"))

    # ─── (3) Per-view rendering + 2D metrics ───────────────────────────
    print(f"\n=== (3) Per-view metrics ({len(poses)} views) ===")
    rows = []
    for vi, c2w in enumerate(poses):
        # Render method's full scene at this view
        method_scene_meshes = list(aligned_meshes.values()) + [bg_aligned]
        pred_rgb = render_scene(method_scene_meshes, K, c2w, (H, W))
        # Per-object silhouettes
        gt_view = np.asarray(Image.open(args.gt_dir / f"views/{vi:04d}.png").convert("RGB"))
        for slug, am in aligned_meshes.items():
            pred_sil = render_scene([am], K, c2w, (H, W), silhouette=True)
            gt_sil = np.asarray(Image.open(args.gt_dir / f"masks/{slug}/{vi:04d}.png"))
            iou = silhouette_iou(pred_sil, gt_sil)
            rows.append({"view": vi, "slug": slug, "iou": iou})
        # Masked SSIM on bg (table region only)
        bg_mask = np.asarray(Image.open(args.gt_dir / f"masks/table/{vi:04d}.png"))
        ssim = masked_ssim(pred_rgb, gt_view, bg_mask)
        rows.append({"view": vi, "slug": "_bg_ssim_", "iou": ssim})
        if (vi + 1) % 4 == 0 or vi == len(poses) - 1:
            print(f"  view {vi+1}/{len(poses)} done")

    # CSV out
    import csv
    with open(out / "per_view_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["view", "slug", "iou"])
        wr.writeheader(); wr.writerows(rows)

    # ─── (4) Headline plot: IoU vs view ────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    slugs = sorted(method_meshes.keys())
    for slug in slugs:
        ys = [r["iou"] for r in rows if r["slug"] == slug]
        ax.plot(range(len(ys)), ys, marker="o", label=slug)
    bg_ys = [r["iou"] for r in rows if r["slug"] == "_bg_ssim_"]
    ax.plot(range(len(bg_ys)), bg_ys, marker="x", linestyle="--", color="k", label="bg masked-SSIM")
    ax.set_xlabel("view index (azimuth = 360° × view/N)")
    ax.set_ylabel("silhouette IoU / SSIM")
    ax.set_ylim(0, 1.05); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_title(f"Multi-view consistency — {Path(args.method_dir).name}")
    fig.tight_layout()
    fig.savefig(str(out / "iou_vs_view.png"), dpi=120)
    plt.close(fig)
    print(f"\n[done] outputs in {out}")
    print(f"  per_object_metrics.json (CD + F-score per object)")
    print(f"  per_view_metrics.csv     (IoU + SSIM per view)")
    print(f"  iou_vs_view.png          headline plot")


if __name__ == "__main__":
    main()
