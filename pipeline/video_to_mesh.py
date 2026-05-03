"""Video → 4-view RGBA → Hunyuan3D-2mv mesh.

For an orbit video (real or generated, e.g. by pipeline.wan_orbit), sample
4 evenly-spaced frames, remove the background via rembg, feed to Hunyuan3D-2mv
shape + Paint. No DA3 / camera-pose estimation needed; we trust the temporal
spacing of the orbit video as an azimuth proxy.

CLI usage (diorama env):
    python -m pipeline.video_to_mesh <video.mp4> <out_dir> [--n-frames 4]

Outputs:
    out_dir/{front,right,back,left}.png   bg-removed RGBA crops
    out_dir/<stem>_mesh_untextured.glb
    out_dir/<stem>_mesh.glb               textured
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/work/zehua/cache/huggingface")
sys.path.insert(0, "/work/zehua/dev/diorama/OpenReal2Sim/third_party/Hunyuan3D-2")

import cv2
import numpy as np
import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import (
    Hunyuan3DDiTFlowMatchingPipeline,
    FaceReducer, FloaterRemover, DegenerateFaceRemover,
)
from hy3dgen.texgen import Hunyuan3DPaintPipeline


def _evenly_spaced_idx(n_total: int, n_pick: int) -> list[int]:
    """Pick n_pick evenly-spaced indices from [0, n_total). e.g., n_total=49,
    n_pick=4 → [0, 12, 24, 36]."""
    return [int(round(i * (n_total - 1) / max(n_pick - 1, 1)))
            if n_pick > 1 else 0
            for i in range(n_pick)]


def video_to_mesh(video_path: Path, out_dir: Path, *, n_frames: int = 4):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem.replace("_orbit", "")

    print(f"[video→mesh] reading {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    frames_list = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_list.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    frames = np.stack(frames_list, axis=0)
    T = frames.shape[0]
    print(f"  {T} frames, shape {frames.shape[1:]}")

    idxs = _evenly_spaced_idx(T, n_frames)
    names = ["front", "right", "back", "left"][:n_frames]
    print(f"  sampling indices {idxs} as {names}")

    print("[rembg] removing background")
    bg_remover = BackgroundRemover()
    rgba_views = {}
    for name, fi in zip(names, idxs):
        rgb = Image.fromarray(frames[fi]).convert("RGB")
        rgba = bg_remover(rgb)
        rgba.save(out_dir / f"{name}.png")
        rgba_views[name] = rgba
        print(f"  {name} (frame {fi}) → {name}.png")

    print("[hy3d] loading Shape pipeline …")
    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv", variant="fp16",
    )
    t0 = time.time()
    mesh = shape_pipe(
        image=rgba_views, num_inference_steps=50, octree_resolution=256,
        num_chunks=20000, generator=torch.manual_seed(42), output_type="trimesh",
    )[0]
    for cleaner in (FloaterRemover(), DegenerateFaceRemover(), FaceReducer()):
        mesh = cleaner(mesh)
    print(f"[hy3d] Shape: {time.time()-t0:.1f}s  V={len(mesh.vertices):,} F={len(mesh.faces):,}")

    untex = out_dir / f"{stem}_mesh_untextured.glb"
    mesh.export(str(untex))
    print(f"  wrote {untex.name}")

    print("[hy3d] loading Paint pipeline …")
    paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    t0 = time.time()
    mesh = paint_pipe(mesh, image=rgba_views["front"])
    print(f"[hy3d] Paint: {time.time()-t0:.1f}s")
    out = out_dir / f"{stem}_mesh.glb"
    mesh.export(str(out))
    print(f"\n[done] wrote {out} ({out.stat().st_size/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n-frames", type=int, default=4)
    args = ap.parse_args()
    video_to_mesh(args.video, args.out_dir, n_frames=args.n_frames)


if __name__ == "__main__":
    main()
