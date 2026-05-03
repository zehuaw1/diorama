# Diorama — Single-Image Real2Sim via Video Diffusion

**Course:** 6.8300 Computer Vision (Spring 2026) — Project
**Authors:** Zehua Wang, Joy Zhuo

## Goal

Convert a single RGB photo of a tabletop scene into a MuJoCo simulation
with per-object rigid bodies that a robot (Franka Panda) can interact with.

## Core hypothesis

A video-diffusion-based view synthesizer + pose-free MVS pipeline produces
**more simulation-ready geometry** from a single image than monocular depth
back-projection, on three axes:
1. Occluded back-side geometry
2. Metric-scale consistency across objects
3. Thin-structure fidelity

Rationale: image-to-video diffusion models (Veo, Wan 2.1, CogVideoX, etc.)
hallucinate temporally coherent novel views, effectively giving multi-view
observations for free. No existing real2sim pipeline uses them this way.

## Pipeline (8 stages)

| # | Stage | Tool | Ours? |
|---|---|---|---|
| 1 | Image → clean-bg image | multimodal model (e.g. Gemini "create image") | manual prep |
| 2 | Two images → two orbital videos (~8 s, 360°) | image-to-video diffusion | manual prep |
| 3 | DA3 on main video | depth + cameras + pointcloud | **contribution** |
| 4 | DA3 + 3DGS on bg video → TSDF mesh | gsplat + Open3D | **contribution** |
| 5 | SAM2-video on main → per-object masks | Grounded-DINO + SAM2 | off-the-shelf |
| 6 | 4-view spread → Hunyuan3D-2mv per object | shape DiT + Paint diffusion | off-the-shelf |
| 7 | Per-object pointcloud + Sim3 ICP placement | trimesh ICP | off-the-shelf |
| 8 | Finalize: gravity-up + table crop + lift | custom | off-the-shelf |

Stages 3–4 are the novel contribution (using diffusion-generated video as
DA3 input). Stages 5–8 are deliberately off-the-shelf.

## Baseline

Same input (single image) goes through **OpenReal2Sim** (RoLA's
single-image-real2sim pipeline). OR2S replaces stages 3–4 with monocular
depth (MoGe) + back-projection (a 2.5D point cloud of the visible front
surface only) and uses the same Hunyuan3D-2 for object meshes.

## Evaluation

**Synthetic eval** (controlled GT, drives quantitative metrics):
- `eval/synth_scene.py` builds a tabletop scene from real GSO meshes (e.g. a
  Travel Mate notebook, a coffee mug, a Cole Hardware hammer) at known poses
  on a known table, renders held-out test views with PyTorch3D.
- `eval/run_eval.py` aligns method outputs (per-object glbs + bg glb) to GT
  via Sim3 ICP, then computes:
  - **Per-object 3D**: Chamfer distance + F-score @ {5, 10, 20} mm
  - **Per-view 2D**: silhouette IoU + masked SSIM at all held-out views
- Generates `iou_vs_view.png` headline plot.

**Real-world qualitative**:
- Run `run_e2e.py` on a real photo (single image → diffusion video → ...).
- Side-by-side: reconstructed scene from input view vs novel back-side render,
  compared with depth baseline.
- Failure-mode walkthrough.

## Running the diorama pipeline (ours)

End-to-end on the included example videos:

```bash
cd diorama
source /opt/miniconda/bin/activate /work/$USER/.conda/envs/diorama-pipeline
export HF_HOME=/work/$USER/cache/huggingface
export TORCH_HOME=/work/$USER/cache/torch
export TORCH_EXTENSIONS_DIR=/work/$USER/cache/torch_extensions
export HY3DGEN_MODELS=/work/$USER/cache/hy3dgen

python run_e2e_eval.py
# → outputs/eval_method/final/scene_final.glb
```

What `run_e2e_eval.py` runs (each stage is also independently runnable as
its own module — useful when iterating on one stage):

```bash
# 1. DA3 on main video (per-frame depth + camera, no GS)
python -m pipeline.da3 data/eval/sim_small.mp4 outputs/eval_method/main_da3

# 2. DA3 + 3DGS on bg video (gs_ply for clean TSDF mesh)
python -m pipeline.da3 data/eval/table_clean_small.mp4 outputs/eval_method/bg_da3 --gs

# 3. gs_to_mesh on bg gs_ply → 3DGS-derived TSDF mesh (the bg geometry)
python -m pipeline.gs_mesh outputs/eval_method/bg_da3 outputs/eval_method/bg_da3/mesh

# 4. SAM2-video on main video → per-object + table masks
#    (uses the `diorama` env — sam2 + grounded-dino live there)
/work/$USER/.conda/envs/diorama/bin/python -m pipeline.sam_masks \
    outputs/eval_method/main_da3/input_images outputs/eval_method/masks \
    --object "laptop|open laptop computer." \
    --object "mug|white ceramic coffee mug." \
    --object "hammer|rubber mallet with yellow handle." \
    --table "wooden tabletop."

# 5. Per-object meshes (4 spread views → Hunyuan3D-2mv)
/work/$USER/.conda/envs/diorama/bin/python -m pipeline.object_meshes \
    outputs/eval_method/main_da3 outputs/eval_method/masks outputs/eval_method/object_meshes \
    --slug laptop --slug mug --slug hammer

# 6. Per-object pointclouds (mask × DA3 pts3d × all frames)
python -m pipeline.target_pcds \
    outputs/eval_method/main_da3 outputs/eval_method/masks outputs/eval_method/target_pcds \
    --slug laptop --slug mug --slug hammer

# 7. Sim3 ICP each object mesh into its target pointcloud
python -m pipeline.icp_place \
    outputs/eval_method/target_pcds outputs/eval_method/placed \
    --npz outputs/eval_method/main_da3/exports/npz/results.npz \
    --table-masks outputs/eval_method/masks/table/masks \
    --pair laptop=outputs/eval_method/object_meshes/laptop_mesh.glb \
    --pair mug=outputs/eval_method/object_meshes/mug_mesh.glb \
    --pair hammer=outputs/eval_method/object_meshes/hammer_mesh.glb

# 8. Finalize: gravity-up + table crop + per-object lift
python -m pipeline.finalize \
    outputs/eval_method/bg_da3/mesh/scene_3dgs_mesh_2sided.glb \
    outputs/eval_method/placed outputs/eval_method/final \
    --table-plane-json outputs/eval_method/placed/table_plane.json
```

For your own scene: copy `run_e2e_eval.py` to `run_e2e_<name>.py`, edit the
two video paths and the `OBJECTS` list (slug + Grounded-DINO prompt), run.

### Diagnostics

When per-object placement looks wrong, the usual suspects are: SAM masks
missing in many frames, DA3 inter-frame pose drift, or Hy3D mesh in the
wrong orientation. Two ready-made diagnostics:

```bash
# A. World cloud coloured by SAM mask category (blue=laptop, green=mug, ...).
#    Quickly shows whether DA3 reconstruction is coherent + masks reach 3D.
python -m eval.colorize_pcd \
    outputs/eval_method/main_da3 outputs/eval_method/masks \
    outputs/eval_method/main_da3/scene_colored.glb \
    --slug laptop=blue --slug mug=green --slug hammer=red

# B. Per-frame "render world cloud through DA3's estimated pose vs GT image".
#    If the right side warps relative to the left, DA3 has pose drift on this
#    video.
python -m eval.render_back_compare \
    outputs/eval_method/main_da3 outputs/eval_method/back_compare --stride 3
```

## Running the OpenReal2Sim baseline

OR2S works in the `diorama` env (the second of the two envs that
`scripts/setup_env.sh` builds — `setup_env.sh` patches mega-sam for
torch ≥ 2.10 + Blackwell sm_120 and registers OR2S in the env via
`.pth` files).

```bash
# Clone OR2S separately (it's not a submodule of this repo).
git clone --recurse-submodules https://github.com/PointsCoder/OpenReal2Sim.git
export OPENREAL2SIM=$PWD/OpenReal2Sim

# Re-run setup_env.sh with OPENREAL2SIM set to install + patch OR2S deps:
OPENREAL2SIM=$OPENREAL2SIM bash /path/to/diorama/scripts/setup_env.sh
bash /path/to/diorama/scripts/download_checkpoints.sh --or2s
```

Per-image OR2S run (e.g. compare against ours on `data/eval/sim_small.mp4`'s
input frame):

```bash
cd $OPENREAL2SIM
source /opt/miniconda/bin/activate /work/$USER/.conda/envs/diorama
export HF_HOME=/work/$USER/cache/huggingface

# 1. Drop input image into data/<key>.png; add <key> to config/config.yaml
#    under top-level keys: + define a local entry (resize, optional intrinsics).
cp /path/to/diorama/data/eval/some_input.png data/diorama_input.png
# Edit config/config.yaml manually.

# 2. Preprocess: MoGe depth + camera intrinsics
python openreal2sim/preprocess/preprocess_manager.py --key_name diorama_input

# 3. Segmentation. The default OR2S workflow is interactive (Gradio GUI):
python openreal2sim/reconstruction/tools/segmentation_annotator.py
#    Click each object + the ground; press "Save mask_dict".
#    Alternative for headless / scripted runs: build a mask_dict.pkl
#    programmatically and patch it into outputs/<key>/scene/scene.pkl
#    (see segmentation_annotator.save_mask_dict for the format).

# 4. Reconstruction agent: bg inpainting → bg mesh → per-object Hy3D meshes
#    → scenario assembly → collision optimization
python openreal2sim/reconstruction/recon_agent.py --key diorama_input

# Output: outputs/diorama_input/simulation/{scene_optimized.glb, *_optimized.glb,
#                                            background_registered.glb, scene.json}
```

**Common OR2S gotchas**:

- **MoGe depth has `inf` pixels** on textureless background regions (in
  synthetic renders especially). OR2S then computes
  `aabb_center = (min+max)/2 = NaN`, poisoning all transforms downstream.
  Fix: clip inf depths in `outputs/<key>/scene/scene.pkl` before
  `recon_agent` (we do this at ~10.5 m for tabletop scenes).
- **No GT depth file** → OR2S skips its depth_calibration stage. Method
  meshes are then in MoGe's arbitrary metric scale; eval-time Sim3 ICP
  recovers scale.
- **Hy3D Paint subfolder**: OR2S explicitly sets
  `subfolder='hunyuan3d-paint-v2-0'` because the default
  `hunyuan3d-paint-v2-0-turbo` is missing safetensors on HF (only `.bin`).
  If you write your own Hy3D wrapper, do the same.

## Scope / non-goals

- No model training from scratch
- No real-robot deployment
- Main known limitation: open video diffusion models lack reliable
  static-scene + locked-camera-trajectory control. Mitigation: prompt
  engineering (see README) + DA3's relative robustness to imperfect
  trajectories. Real-photo videos work much better than diffusion-generated.

## Timeline (4 weeks)

- Week 1: end-to-end pass on one image
- Week 2: segmentation, mesh extraction, first grasp
- Week 3: baseline comparison on all scenes
- Week 4: blog write-up and demo video

## Key references

DA3 (pose-free MVS); 3DGS, SuGaR (mesh extraction); SAM2 + Grounded-DINO
(segmentation); Hunyuan3D-2/2mv (per-object mesh); CoACD (convex
decomposition); MuJoCo; YCB / GSO (eval objects). Baseline anchors: RoLA
(mono-depth real2sim), Gen2Sim (per-object 3D gen), SplatSim (dense
multi-view).
