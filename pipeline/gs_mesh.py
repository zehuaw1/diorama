"""3DGS gs_ply → TSDF mesh via gsplat depth render + Open3D ScalableTSDFVolume.

CLI usage:
    python -m pipeline.gs_mesh outputs/bg_da3 outputs/bg_da3/mesh

Inputs (from a DA3 with-gs run):
    da3_dir/gs_ply/0000.ply            3D Gaussians (xyz, scale, rot, opacity, SH)
    da3_dir/cameras.bin, images.bin    COLMAP cameras (we symlink to sparse/0/)

Outputs:
    out_dir/scene_3dgs_mesh.glb         single-sided
    out_dir/scene_3dgs_mesh_2sided.glb  faces duplicated with reverse winding
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from gsplat.rendering import rasterization
from plyfile import PlyData


def _load_3dgs_ply(path: Path):
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    opacity = np.asarray(v["opacity"]).astype(np.float32)
    scales = np.stack([v[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float32)
    rotations = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float32)
    f_dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], axis=1).astype(np.float32)
    rest = [k for k in v.data.dtype.names if k.startswith("f_rest_")]
    if rest:
        f_rest = np.stack([v[k] for k in sorted(rest, key=lambda s: int(s.split("_")[-1]))],
                          axis=1).astype(np.float32)
        n_extra = f_rest.shape[1] // 3
        f_rest = f_rest.reshape(-1, 3, n_extra)
    else:
        f_rest = np.zeros((xyz.shape[0], 3, 0), dtype=np.float32)
    f_dc = f_dc.reshape(-1, 3, 1)
    sh = np.concatenate([f_dc, f_rest], axis=2)             # (N, 3, K)
    sh = np.transpose(sh, (0, 2, 1))                        # gsplat: (N, K, 3)
    return xyz, scales, rotations, opacity, sh


def _read_colmap(colmap_dir: Path):
    """COLMAP binary reader for cameras.bin + images.bin (PINHOLE only)."""
    sparse = colmap_dir / "sparse" / "0"
    if not sparse.exists():
        sparse = colmap_dir
    cameras = {}
    with open(sparse / "cameras.bin", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cam_id = struct.unpack("<i", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            w = struct.unpack("<Q", f.read(8))[0]; h = struct.unpack("<Q", f.read(8))[0]
            n_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5,
                        8: 4, 9: 5, 10: 12, 11: 5}[model_id]
            params = np.array(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            cameras[cam_id] = (model_id, w, h, params)
    images = []
    with open(sparse / "images.bin", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            img_id = struct.unpack("<i", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<i", f.read(4))[0]
            name = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00": break
                name += ch
            n_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * n_pts2d)
            images.append({"qvec": np.array([qw, qx, qy, qz]),
                           "tvec": np.array([tx, ty, tz]),
                           "camera_id": cam_id, "name": name.decode()})
    return cameras, images


def _qvec_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,     1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,     2*y*z + 2*x*w,     1 - 2*x*x - 2*y*y],
    ])


def gs_to_mesh(da3_dir: Path, out_dir: Path, *,
               voxel: float = 0.005, sdf_trunc: float = 0.04,
               depth_trunc: float = 3.0, render_scale: float = 1.0):
    da3_dir = Path(da3_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Symlink cameras/images.bin into sparse/0/ if needed (DA3 puts them at root)
    sparse = da3_dir / "sparse" / "0"
    if not (sparse / "cameras.bin").exists():
        sparse.mkdir(parents=True, exist_ok=True)
        for f in ("cameras.bin", "images.bin"):
            src = da3_dir / f
            if src.exists() and not (sparse / f).exists():
                (sparse / f).symlink_to(f"../../{f}")

    ply_path = da3_dir / "gs_ply" / "0000.ply"
    if not ply_path.exists():
        raise FileNotFoundError(f"missing gs_ply at {ply_path}; rerun DA3 with --gs")

    print(f"[gs_mesh] loading {ply_path.name}")
    xyz, scales_log, rots, opacity_logit, sh = _load_3dgs_ply(ply_path)
    device = torch.device("cuda")
    means = torch.from_numpy(xyz).to(device)
    scales = torch.exp(torch.from_numpy(scales_log).to(device))
    quats = torch.from_numpy(rots).to(device)
    quats = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    opacities = torch.sigmoid(torch.from_numpy(opacity_logit).to(device))
    colors = torch.from_numpy(sh).to(device)
    sh_degree = int(np.sqrt(colors.shape[1]) - 1)

    cams, imgs = _read_colmap(da3_dir)
    print(f"[gs_mesh] {len(imgs)} cameras, {len(cams)} intrinsics")

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for i, im in enumerate(imgs):
        cam_id = im["camera_id"]
        _, w, h, params = cams[cam_id]
        rw, rh = int(w * render_scale), int(h * render_scale)
        fx, fy, cx, cy = params[:4]
        K = torch.tensor([[fx*render_scale, 0, cx*render_scale],
                          [0, fy*render_scale, cy*render_scale],
                          [0, 0, 1]], dtype=torch.float32, device=device).unsqueeze(0)
        R = _qvec_to_R(im["qvec"])
        t = im["tvec"]
        view = np.eye(4, dtype=np.float32); view[:3, :3] = R; view[:3, 3] = t
        view_t = torch.from_numpy(view).to(device).unsqueeze(0)

        with torch.no_grad():
            renders, _, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities,
                colors=colors, viewmats=view_t, Ks=K, width=rw, height=rh,
                sh_degree=sh_degree, render_mode="RGB+D",
            )
        rgb = renders[0, ..., :3].clamp(0, 1).cpu().numpy()
        depth = renders[0, ..., 3].cpu().numpy()
        depth = np.where((depth > 0) & (depth < depth_trunc), depth, 0.0).astype(np.float32)
        rgb_u8 = (rgb * 255).astype(np.uint8)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_u8), o3d.geometry.Image(depth),
            depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(rw, rh, K[0, 0, 0].item(), K[0, 1, 1].item(),
                                                 K[0, 0, 2].item(), K[0, 1, 2].item())
        volume.integrate(rgbd, intr, view.astype(np.float64))
        if (i + 1) % 16 == 0 or i == len(imgs) - 1:
            print(f"  integrated {i + 1}/{len(imgs)}")

    print("[gs_mesh] extracting mesh from TSDF…")
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices); f = np.asarray(mesh.triangles)
    c = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    print(f"[gs_mesh] V={len(v):,} F={len(f):,}")

    out1 = out_dir / "scene_3dgs_mesh.glb"
    trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False).export(str(out1))
    f2 = np.concatenate([f, f[:, [0, 2, 1]]])
    out2 = out_dir / "scene_3dgs_mesh_2sided.glb"
    trimesh.Trimesh(vertices=v, faces=f2, vertex_colors=c, process=False).export(str(out2))
    print(f"[gs_mesh] wrote {out1.name} ({out1.stat().st_size/1e6:.1f} MB) "
          f"+ {out2.name}")
    return out2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("da3_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--voxel", type=float, default=0.005)
    ap.add_argument("--sdf-trunc", type=float, default=0.04)
    ap.add_argument("--depth-trunc", type=float, default=3.0)
    args = ap.parse_args()
    gs_to_mesh(args.da3_dir, args.out_dir, voxel=args.voxel,
               sdf_trunc=args.sdf_trunc, depth_trunc=args.depth_trunc)


if __name__ == "__main__":
    main()
