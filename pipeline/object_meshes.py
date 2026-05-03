"""Per-object meshes from MAIN-VIDEO multi-view SAM crops → Hunyuan3D-2mv.

For each object: pick 4 frames whose camera azimuths around the object's
3D centroid are closest to (0°, 90°, 180°, 270°), crop with the SAM mask
as alpha → RGBA, feed all 4 to Hy3D-2mv shape pipeline, then bake texture
via Hy3D-2 Paint pipeline (single front view).

CLI usage (run with diorama env which has hy3dgen):
    python -m pipeline.object_meshes <da3_dir> <masks_dir> <out_dir> \\
        --slug laptop --slug water_bottle ...

Inputs:
    da3_dir/exports/npz/results.npz       per-frame depth + intrinsics + extrinsics
    da3_dir/input_images/<i:06d>.png      frames
    masks_dir/<slug>/masks/<i:06d>.png    SAM2-video propagated masks

Outputs:
    out_dir/<slug>_mesh_untextured.glb
    out_dir/<slug>_mesh.glb               textured
    out_dir/<slug>/{front,right,back,left}.png   the 4 RGBA crops fed to Hy3D
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", f"/work/{os.environ.get('USER', 'zehua')}/cache/huggingface")

# Hunyuan3D-2 from our local third_party submodule. Override via
# DIORAMA_HY3D_ROOT if you keep it elsewhere.
HY3D_ROOT = Path(os.environ.get(
    "DIORAMA_HY3D_ROOT",
    str(Path(__file__).resolve().parent.parent / "third_party/Hunyuan3D-2")))
sys.path.insert(0, str(HY3D_ROOT))

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402
from PIL import Image                                                    # noqa: E402

from hy3dgen.shapegen import (                                           # noqa: E402
    Hunyuan3DDiTFlowMatchingPipeline,
    FaceReducer, FloaterRemover, DegenerateFaceRemover,
)
from hy3dgen.texgen import Hunyuan3DPaintPipeline                        # noqa: E402


def _w2c_to_c2w(ext_w2c_3x4: np.ndarray) -> np.ndarray:
    M = np.eye(4); M[:3, :4] = ext_w2c_3x4; return np.linalg.inv(M)


def _scene_centroid(d: dict) -> np.ndarray:
    """Median back-projected world point across (subsampled) frames."""
    depth = d["depth"]; intr = d["intrinsics"]; ext_w2c = d["extrinsics"]
    pts = []
    rng = np.random.default_rng(0)
    for i in range(0, len(depth), 4):
        c2w = _w2c_to_c2w(ext_w2c[i])
        K = intr[i]; H, W = depth[i].shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = (depth[i] > 0.05) & np.isfinite(depth[i])
        u, v, dz = u[valid], v[valid], depth[i][valid]
        Xc = (u - K[0, 2]) * dz / K[0, 0]; Yc = (v - K[1, 2]) * dz / K[1, 1]
        pc = np.stack([Xc, Yc, dz], axis=1)
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
        if len(pw) > 5000:
            pw = pw[rng.choice(len(pw), 5000, replace=False)]
        pts.append(pw)
    return np.median(np.concatenate(pts, 0), axis=0)


def _pick_4_spread(cam_pos: np.ndarray, centroid: np.ndarray):
    rel = cam_pos - centroid
    rel_c = rel - rel.mean(0)
    _, _, Vt = np.linalg.svd(rel_c, full_matrices=False)
    proj = rel_c @ Vt[:2].T
    angles = np.arctan2(proj[:, 1], proj[:, 0])
    targets_deg = [0.0, 90.0, 180.0, 270.0]
    chosen, used = [], set()
    for t in targets_deg:
        diff = np.angle(np.exp(1j * (angles - np.deg2rad(t))))
        order = np.argsort(np.abs(diff))
        for j in order:
            if int(j) not in used:
                chosen.append(int(j)); used.add(int(j)); break
    return chosen, angles


def _crop_rgba(frame_path: Path, mask: np.ndarray, *, pad_frac: float = 0.10) -> Image.Image:
    rgb = np.asarray(Image.open(frame_path).convert("RGB"))
    H, W = rgb.shape[:2]
    if mask.shape != (H, W):
        mask = (np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                           .resize((W, H), Image.NEAREST)) > 127)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    y1, y2 = ys.min(), ys.max(); x1, x2 = xs.min(), xs.max()
    ph, pw = int((y2 - y1) * pad_frac), int((x2 - x1) * pad_frac)
    y1 = max(0, y1 - ph); y2 = min(H, y2 + ph)
    x1 = max(0, x1 - pw); x2 = min(W, x2 + pw)
    crop_rgb = rgb[y1:y2 + 1, x1:x2 + 1]
    crop_m = mask[y1:y2 + 1, x1:x2 + 1]
    alpha = (crop_m * 255).astype(np.uint8)
    rgba = np.dstack([crop_rgb, alpha])
    return Image.fromarray(rgba, mode="RGBA")


def make_object_meshes(da3_dir: Path, masks_root: Path, out_dir: Path, *,
                       slugs: list[str]):
    da3_dir = Path(da3_dir); masks_root = Path(masks_root); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = da3_dir / "exports/npz/results.npz"
    frames = da3_dir / "input_images"
    d = np.load(str(npz), allow_pickle=True)
    ext = d["extrinsics"]
    cam_pos = np.zeros((len(ext), 3))
    for i in range(len(ext)):
        cam_pos[i] = -ext[i][:, :3].T @ ext[i][:, 3]

    # Load Hy3D-2mv shape + Hy3D-2 paint once, reuse across objects
    print("[hy3d] loading Shape pipeline …")
    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv", variant="fp16",
    )
    print("[hy3d] loading Paint pipeline …")
    paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(
        "tencent/Hunyuan3D-2", subfolder="hunyuan3d-paint-v2-0",
    )
    print("[hy3d] both ready")

    for slug in slugs:
        print(f"\n=== {slug} ===")
        masks_dir = masks_root / slug / "masks"
        if not masks_dir.exists():
            print(f"  [skip] no masks at {masks_dir}")
            continue
        # Object centroid: median of mask × pts3d points across frames
        masks: dict[int, np.ndarray] = {}
        for mp in sorted(masks_dir.glob("*.png")):
            fi = int(mp.stem)
            if fi >= len(ext): continue
            masks[fi] = np.asarray(Image.open(mp).convert("L")) > 127
        if not masks:
            print(f"  [skip] {masks_dir}/*.png empty")
            continue

        depth = d["depth"]; intr = d["intrinsics"]
        H, W = depth.shape[1:]
        pts = []
        for fi, m in masks.items():
            if m.shape != (H, W):
                m_d = (np.asarray(Image.fromarray(m.astype(np.uint8) * 255)
                                  .resize((W, H), Image.NEAREST)) > 127)
            else:
                m_d = m
            c2w = _w2c_to_c2w(ext[fi])
            K = intr[fi]; dz = depth[fi]
            valid = m_d & (dz > 0.05) & np.isfinite(dz)
            u, v = np.where(valid)
            if len(u) == 0: continue
            X = (v - K[0, 2]) * dz[u, v] / K[0, 0]
            Y = (u - K[1, 2]) * dz[u, v] / K[1, 1]
            pc = np.stack([X, Y, dz[u, v]], axis=1)
            pts.append(pc @ c2w[:3, :3].T + c2w[:3, 3])
        if not pts:
            print(f"  [skip] no valid pts3d × mask")
            continue
        obj_centroid = np.median(np.concatenate(pts, 0), axis=0)
        print(f"  centroid = {obj_centroid.round(3).tolist()}")

        # Pick 4 spread views — filter to high-quality (large-mask) frames first
        # (frames with tiny mask = object barely visible, would feed Hy3D-2mv
        # garbage). Keep top 50% by mask area, then pick 4 azimuth-spread frames.
        all_areas = sorted([(int(m.sum()), fi) for fi, m in masks.items()],
                           reverse=True)
        if not all_areas:
            print(f"  [skip] no masks for {slug}")
            continue
        n_keep = max(8, len(all_areas) // 2)
        good = sorted(fi for _, fi in all_areas[:n_keep])
        sub_pos = cam_pos[good]
        chosen_local, angles = _pick_4_spread(sub_pos, obj_centroid)
        chosen = [good[i] for i in chosen_local]
        names = ["front", "right", "back", "left"]
        max_area = all_areas[0][0]
        print(f"  filtered to top {n_keep}/{len(masks)} frames by mask area "
              f"(max={max_area:,})")
        print("  picked frames + azimuths + areas:")
        for n, fi, ang_local in zip(names, chosen, angles[chosen_local]):
            print(f"    {n:>5}: frame {fi:>2}  az={np.degrees(ang_local):+.1f}°  "
                  f"mask_area={int(masks[fi].sum()):,}")

        crop_dir = out_dir / slug
        crop_dir.mkdir(parents=True, exist_ok=True)
        rgba_views = {}
        for name, fi in zip(names, chosen):
            frame_path = frames / f"{fi:06d}.png"
            if not frame_path.exists():
                frame_path = frames / f"{fi:06d}.jpg"
            rgba = _crop_rgba(frame_path, masks[fi])
            rgba.save(crop_dir / f"{name}.png")
            rgba_views[name] = rgba

        # Run Hy3D-2mv
        t0 = time.time()
        mesh = shape_pipe(
            image=rgba_views, num_inference_steps=50, octree_resolution=256,
            num_chunks=20000, generator=torch.manual_seed(42), output_type="trimesh",
        )[0]
        for cleaner in (FloaterRemover(), DegenerateFaceRemover(), FaceReducer()):
            mesh = cleaner(mesh)
        print(f"  Shape: {time.time()-t0:.1f}s  V={len(mesh.vertices):,} F={len(mesh.faces):,}")

        untex = out_dir / f"{slug}_mesh_untextured.glb"
        mesh.export(str(untex))

        t0 = time.time()
        mesh = paint_pipe(mesh, image=rgba_views["front"])
        print(f"  Paint: {time.time()-t0:.1f}s")
        out_path = out_dir / f"{slug}_mesh.glb"
        mesh.export(str(out_path))
        print(f"  → {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("masks_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--slug", type=str, action="append", default=[], required=True,
                    help="object slug; pass multiple times")
    args = ap.parse_args()
    make_object_meshes(args.da3_dir, args.masks_root, args.out_dir, slugs=args.slug)


if __name__ == "__main__":
    main()
