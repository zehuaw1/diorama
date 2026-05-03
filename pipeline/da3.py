"""DA3 inference: video → frames + (depth, intrinsics, extrinsics, [gs_ply]).

CLI usage (must run with diorama-pipeline env):
    python -m pipeline.da3 data/main.mp4 outputs/main_da3 [--gs]

Outputs:
    out_dir/input_images/<i:06d>.png    extracted frames
    out_dir/exports/npz/results.npz     dict[image, depth, conf, intrinsics, extrinsics]
    out_dir/scene.glb                   pointcloud + camera frusta preview
    out_dir/gs_ply/0000.ply             (if --gs) 3D Gaussians for mesh extraction
    out_dir/cameras.bin, images.bin     (if --gs) COLMAP poses
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_da3(video: Path, out_dir: Path, *, with_gs: bool = False,
            fps: float = 8.0, process_res: int = 720,
            num_max_points: int = 10_000_000,
            ref_view_strategy: str = "first") -> Path:
    """Run DA3 on a video. with_gs=True uses the API for gs_ply export.

    ref_view_strategy="first" anchors the world frame at frame 0 — gives
    consistent inter-frame placement; saddle_balanced (DA3 default) wobbles
    on low-texture / synthetic scenes.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if not with_gs:
        subprocess.run([
            sys.executable, "-m", "depth_anything_3.cli", "video", str(video),
            "--fps", f"{fps}", "--process-res", str(process_res),
            "--export-format", "glb-npz",
            "--num-max-points", str(num_max_points),
            "--ref-view-strategy", ref_view_strategy,
            "--export-dir", str(out_dir), "--auto-cleanup",
        ], check=True)
        return out_dir

    # gs_ply export requires the API (CLI doesn't expose --infer-gs)
    frames_dir = out_dir / "input_images"
    if not frames_dir.exists() or not any(frames_dir.iterdir()):
        subprocess.run([
            sys.executable, "-m", "depth_anything_3.cli", "video", str(video),
            "--fps", f"{fps}", "--process-res", str(process_res),
            "--export-format", "glb-npz",
            "--num-max-points", str(num_max_points),
            "--ref-view-strategy", ref_view_strategy,
            "--export-dir", str(out_dir), "--auto-cleanup",
        ], check=True)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch  # noqa: E402
    from depth_anything_3.api import DepthAnything3  # noqa: E402

    images = sorted(str(p) for p in frames_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"[da3+gs] {len(images)} frames")
    model = DepthAnything3.from_pretrained(
        "depth-anything/DA3NESTED-GIANT-LARGE-1.1").to("cuda")
    print(f"[da3+gs] model loaded, peak VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

    model.inference(
        images,
        export_dir=str(out_dir),
        export_format="gs_ply-colmap-glb-npz",
        infer_gs=True,
        process_res=process_res,
        num_max_points=num_max_points,
    )
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--gs", action="store_true", help="Also export gs_ply (3D Gaussians)")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--process-res", type=int, default=720)
    ap.add_argument("--num-max-points", type=int, default=10_000_000)
    args = ap.parse_args()
    run_da3(args.video, args.out_dir, with_gs=args.gs, fps=args.fps,
            process_res=args.process_res, num_max_points=args.num_max_points)


if __name__ == "__main__":
    main()
