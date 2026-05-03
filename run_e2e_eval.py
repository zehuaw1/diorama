"""End-to-end pipeline driver for the synthetic eval scene.

Same stages as run_e2e.py, but pointed at:
    data/eval/sim_small.mp4         main (full scene with laptop+mug+hammer)
    data/eval/table_clean_small.mp4 bg-only (table with no objects)

Object slugs match the synth GT (eval/synth_scene.py): laptop, mug, hammer.

Outputs land in outputs/eval_method/ so they don't collide with run_e2e.py
outputs. The final per-object glbs and bg glb feed eval/run_eval.py.

Usage (from /work/zehua/dev/diorama/diorama):
    python run_e2e_eval.py
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = Path("/work/zehua/dev/diorama/diorama")
PIPELINE = "/work/zehua/.conda/envs/diorama-pipeline/bin/python"
HY3D = "/work/zehua/.conda/envs/diorama/bin/python"

MAIN_VIDEO = ROOT / "data/eval/sim_small.mp4"
BG_VIDEO   = ROOT / "data/eval/table_clean_small.mp4"
OUT        = ROOT / "outputs/eval_method"

OBJECTS = [
    ("laptop", "open laptop computer."),
    ("mug",    "white ceramic coffee mug."),
    ("hammer", "rubber mallet with yellow handle."),
]
TABLE_PROMPT = "wooden tabletop."


def run(cmd, cwd=None):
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

    print("\n=== 1) DA3 on main video ===")
    run([PIPELINE, "-m", "pipeline.da3", MAIN_VIDEO, main_da3], cwd=ROOT)

    print("\n=== 2) DA3 + gs on bg video ===")
    run([PIPELINE, "-m", "pipeline.da3", BG_VIDEO, bg_da3, "--gs"], cwd=ROOT)

    print("\n=== 3) gs_to_mesh (bg) ===")
    run([PIPELINE, "-m", "pipeline.gs_mesh", bg_da3, bg_da3 / "mesh"], cwd=ROOT)

    print("\n=== 4) SAM2-video masks (main) ===")
    sam_cmd = [HY3D, "-m", "pipeline.sam_masks",
               main_da3 / "input_images", masks]
    for slug, prompt in OBJECTS:
        sam_cmd += ["--object", f"{slug}|{prompt}"]
    sam_cmd += ["--table", TABLE_PROMPT]
    run(sam_cmd, cwd=ROOT)

    print("\n=== 5) Per-object meshes (Hy3D-2mv) ===")
    obj_cmd = [HY3D, "-m", "pipeline.object_meshes", main_da3, masks, objects]
    for slug, _ in OBJECTS:
        obj_cmd += ["--slug", slug]
    run(obj_cmd, cwd=ROOT)

    print("\n=== 6) Per-object target pointclouds ===")
    tgt_cmd = [PIPELINE, "-m", "pipeline.target_pcds", main_da3, masks, targets]
    for slug, _ in OBJECTS:
        tgt_cmd += ["--slug", slug]
    run(tgt_cmd, cwd=ROOT)

    print("\n=== 7) ICP placement ===")
    icp_cmd = [PIPELINE, "-m", "pipeline.icp_place",
               targets, placed,
               "--npz", main_da3 / "exports/npz/results.npz",
               "--table-masks", masks / "table/masks"]
    for slug, _ in OBJECTS:
        icp_cmd += ["--pair", f"{slug}={objects / f'{slug}_mesh.glb'}"]
    run(icp_cmd, cwd=ROOT)

    print("\n=== 8) Finalize (gravity + crop + lift) ===")
    run([PIPELINE, "-m", "pipeline.finalize",
         bg_mesh, placed, final,
         "--table-plane-json", placed / "table_plane.json"], cwd=ROOT)

    print(f"\n=== DONE ===\n→ {final / 'scene_final.glb'}")


if __name__ == "__main__":
    main()
