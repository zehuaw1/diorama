"""TSDF-fused per-object surface from masked DA3 depths.

Replaces the per-frame concat in `target_pcds.py` with multi-view TSDF
fusion. For each slug, integrate every frame's depth into a TSDF volume —
but only at pixels inside the SAM2 mask for that object. Per-frame depth
disagreement gets averaged near the surface; non-object pixels are skipped
so the table/wall behind doesn't leak in.

CLI usage (diorama-pipeline env):
    python -m pipeline.target_pcds_tsdf <da3_dir> <masks_root> <out_dir> \\
        --slug laptop --slug mug --slug hammer \\
        [--voxel 0.003] [--sdf-trunc 0.012] [--depth-trunc 5.0]

Outputs (per slug):
    out_dir/<slug>.ply        sampled point cloud (for ICP target compat)
    out_dir/<slug>_tsdf.glb   triangle mesh (visual sanity)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image


def _resize_mask(p: Path, H: int, W: int) -> np.ndarray:
    m = Image.open(str(p)).convert("L").resize((W, H), Image.NEAREST)
    return np.asarray(m, dtype=np.uint8) > 127


def fuse_object(da3_dir: Path, masks_root: Path, out_dir: Path, *,
                slugs: list[str], voxel: float = 0.003, sdf_trunc: float = 0.012,
                depth_trunc: float = 5.0, conf_percentile: float = 40.0,
                samples_per_obj: int = 100_000):
    da3_dir = Path(da3_dir); masks_root = Path(masks_root); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(str(da3_dir / "exports/npz/results.npz"), allow_pickle=True)
    images = npz["image"]; depths = npz["depth"]; conf = npz["conf"]
    intr = npz["intrinsics"]; ext_w2c = npz["extrinsics"]
    N, H, W = depths.shape
    print(f"[tsdf] DA3 frames: {N} @ {W}x{H}")

    conf_thr = float(np.percentile(conf, conf_percentile))
    print(f"[tsdf] conf p{conf_percentile} = {conf_thr:.3f}")

    for slug in slugs:
        md = masks_root / slug / "masks"
        if not md.exists():
            print(f"  [skip] {slug}: no mask dir at {md}")
            continue

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel, sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        n_integrated = 0
        for i in range(N):
            mp = md / f"{i:06d}.png"
            if not mp.exists():
                continue
            mask = _resize_mask(mp, H, W)
            if mask.sum() < 50:  # too few pixels — useless contribution
                continue

            # Mask out non-object pixels + low-conf pixels + bad depths
            valid = mask & (conf[i] >= conf_thr) & np.isfinite(depths[i]) & (depths[i] > 0.05)
            d = np.where(valid, depths[i], 0.0).astype(np.float32)
            rgb = np.ascontiguousarray(images[i]).astype(np.uint8)

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb), o3d.geometry.Image(d),
                depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False,
            )
            K = intr[i]
            cam_intr = o3d.camera.PinholeCameraIntrinsic(
                W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
            ext = np.eye(4, dtype=np.float64); ext[:3, :4] = ext_w2c[i]
            volume.integrate(rgbd, cam_intr, ext)
            n_integrated += 1
        if n_integrated == 0:
            print(f"  [skip] {slug}: no usable frames")
            continue

        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        v = np.asarray(mesh.vertices); f = np.asarray(mesh.triangles)
        c = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
        if len(v) == 0:
            print(f"  [skip] {slug}: TSDF produced empty mesh")
            continue
        tm = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False)
        glb_out = out_dir / f"{slug}_tsdf.glb"
        tm.export(str(glb_out))

        # Sample dense points from the surface for ICP target
        n_samples = min(samples_per_obj, max(10_000, len(v) * 4))
        pcd = mesh.sample_points_uniformly(number_of_points=n_samples)
        pts = np.asarray(pcd.points); cols = (np.asarray(pcd.colors) * 255).astype(np.uint8)
        ply_out = out_dir / f"{slug}.ply"
        trimesh.PointCloud(vertices=pts, colors=cols).export(str(ply_out))

        print(f"  {slug:<10}  {n_integrated}/{N} frames  →  V={len(v):,} F={len(f):,}  "
              f"pts={len(pts):,}  ({glb_out.name}, {ply_out.name})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("masks_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--slug", action="append", required=True, default=[])
    ap.add_argument("--voxel", type=float, default=0.003)
    ap.add_argument("--sdf-trunc", type=float, default=0.012)
    ap.add_argument("--depth-trunc", type=float, default=5.0)
    ap.add_argument("--conf-percentile", type=float, default=40.0)
    ap.add_argument("--samples-per-obj", type=int, default=100_000)
    args = ap.parse_args()
    fuse_object(args.da3_dir, args.masks_root, args.out_dir,
                slugs=args.slug, voxel=args.voxel, sdf_trunc=args.sdf_trunc,
                depth_trunc=args.depth_trunc, conf_percentile=args.conf_percentile,
                samples_per_obj=args.samples_per_obj)


if __name__ == "__main__":
    main()
