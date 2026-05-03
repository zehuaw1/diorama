"""End-to-end pipeline orchestrator.

Reads two videos (main + bg-only), runs all stages, writes the final scene.
Uses two conda envs:
    diorama-pipeline  — DA3, Open3D, gsplat, trimesh, SAM2, Grounded-DINO
    diorama           — Hunyuan3D-2 (hy3dgen)

Stages and which env runs them:
    1. DA3 on main (no gs needed)         → diorama-pipeline
    2. DA3 + gs on bg                     → diorama-pipeline
    3. gs_to_mesh on bg gs_ply            → diorama-pipeline
    4. SAM2-video object + table masks    → diorama-pipeline
    5. Per-object meshes (Hy3D-2mv)       → diorama
    6. Per-object 3D pointclouds (target) → diorama-pipeline
    7. ICP placement + table-plane fit    → diorama-pipeline
    8. Finalize (gravity-up + crop + lift)→ diorama-pipeline

Usage:
    python run_e2e.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/work/zehua/dev/diorama/diorama")
PIPELINE = "/work/zehua/.conda/envs/diorama-pipeline/bin/python"
HY3D = "/work/zehua/.conda/envs/diorama/bin/python"

# ---- Configuration -------------------------------------------------------
MAIN_VIDEO = ROOT / "data/mp_small.mp4"
BG_VIDEO   = ROOT / "data/d_b_f_e_f_b_cmp_small.mp4"
OUT        = ROOT / "outputs"

OBJECTS = [
    ("laptop",         "laptop computer."),
    ("water_bottle",   "plastic water bottle."),
    ("drink",          "small red drink container."),
    ("food_container", "transparent plastic food container."),
]
TABLE_PROMPT = "wooden tabletop."


def run(cmd: list[str], cwd: Path | None = None):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)
    print(f"  [{time.time()-t0:.1f}s]")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_da3 = OUT / "main_da3"
    bg_da3   = OUT / "bg_da3"
    bg_mesh  = bg_da3 / "mesh" / "scene_3dgs_mesh_2sided.glb"
    masks    = OUT / "masks"
    objects  = OUT / "object_meshes"
    targets  = OUT / "target_pcds"
    placed   = OUT / "placed"
    final    = OUT / "final"

    # 1. DA3 on main video (no gs, just depth+pose+pointcloud)
    print("\n=== 1) DA3 on main video ===")
    run([PIPELINE, "-m", "pipeline.da3", MAIN_VIDEO, main_da3], cwd=ROOT)

    # 2. DA3 + gs on bg video (gs_ply needed for clean TSDF mesh)
    print("\n=== 2) DA3 + gs on bg video ===")
    run([PIPELINE, "-m", "pipeline.da3", BG_VIDEO, bg_da3, "--gs"], cwd=ROOT)

    # 3. gs_to_mesh on bg gs_ply → 3DGS-derived TSDF mesh
    print("\n=== 3) gs_to_mesh (bg) ===")
    run([PIPELINE, "-m", "pipeline.gs_mesh", bg_da3, bg_da3 / "mesh"], cwd=ROOT)

    # 4. SAM2-video on main: per-object masks + table mask
    # NOTE: sam2 + Grounded-DINO live in the `diorama` env (OpenReal2Sim env),
    # not in `diorama-pipeline`. Use HY3D python.
    print("\n=== 4) SAM2-video masks (main) ===")
    sam_cmd = [HY3D, "-m", "pipeline.sam_masks",
               main_da3 / "input_images", masks]
    for slug, prompt in OBJECTS:
        sam_cmd += ["--object", f"{slug}|{prompt}"]
    sam_cmd += ["--table", TABLE_PROMPT]
    run(sam_cmd, cwd=ROOT)

    # 5. Per-object meshes from main-video SAM crops via Hy3D-2mv
    print("\n=== 5) Per-object meshes (Hy3D-2mv) ===")
    obj_cmd = [HY3D, "-m", "pipeline.object_meshes",
               main_da3, masks, objects]
    for slug, _ in OBJECTS:
        obj_cmd += ["--slug", slug]
    run(obj_cmd, cwd=ROOT)

    # 6. Per-object 3D pointclouds (mask × pts3d, all frames)
    print("\n=== 6) Per-object target pointclouds ===")
    tgt_cmd = [PIPELINE, "-m", "pipeline.target_pcds",
               main_da3, masks, targets]
    for slug, _ in OBJECTS:
        tgt_cmd += ["--slug", slug]
    run(tgt_cmd, cwd=ROOT)

    # 7. ICP placement (target_pcd ↔ source object mesh, Sim3)
    print("\n=== 7) ICP placement ===")
    icp_cmd = [PIPELINE, "-m", "pipeline.icp_place",
               targets, placed,
               "--npz", main_da3 / "exports/npz/results.npz",
               "--table-masks", masks / "table/masks"]
    for slug, _ in OBJECTS:
        icp_cmd += ["--pair", f"{slug}={objects / f'{slug}_mesh.glb'}"]
    run(icp_cmd, cwd=ROOT)

    # 8. Finalize: rotate gravity-up, crop bg to tabletop, lift objects
    print("\n=== 8) Finalize (gravity + crop + lift) ===")
    run([PIPELINE, "-m", "pipeline.finalize",
         bg_mesh, placed, final,
         "--table-plane-json", placed / "table_plane.json"], cwd=ROOT)

    print(f"\n=== DONE ===\n→ {final / 'scene_final.glb'}")


if __name__ == "__main__":
    main()
