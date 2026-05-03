# Diorama

Single-image → MuJoCo-ready scene reconstruction. From a single tabletop
photo, generate two orbital videos (full scene + clean background), run
pose-free MVS + multi-view object meshing, and assemble a sim-ready scene.

The hypothesis: a video-diffusion-based view synthesizer + pose-free MVS
pipeline produces more simulation-ready geometry from a single image than
single-image monocular depth back-projection (the OpenReal2Sim/RoLA
approach we benchmark against).

## What the pipeline does

```
input photo
    │
    ▼
[A] (manual) Use a multimodal model (e.g. Gemini "create image" / nano banana)
    to generate a clean-background version of the photo by prompting it to
    remove the on-table objects. You now have:
      • main image  (original photo)
      • bg image    (same scene, table empty)
    │
    ▼
[B] (manual) Use a video diffusion model on each image with the orbit
    prompt (see "Video preparation" below) to produce two ~8 s 360° orbital
    videos. Crop any black letterbox bars after — they hurt DA3.
      • main_video.mp4
      • bg_video.mp4
    │
    ▼
[C] python run_e2e.py  (the rest of the pipeline)
    1. DA3 on main video           per-frame depth + pose
    2. DA3 + 3DGS on bg video      gs_ply + COLMAP poses
    3. gs_to_mesh on bg            TSDF mesh of the table + walls
    4. SAM2-video on main          per-object masks across all frames
    5. Hunyuan3D-2mv per object    4 spread-azimuth views → textured mesh
    6. Per-object pointclouds      mask × DA3 pts3d, aggregated
    7. ICP placement (Sim3)        fit each object mesh into its pointcloud
    8. Finalize                    gravity-up + table crop + lift
    │
    ▼
final scene.glb (bg mesh + N textured objects, gravity-aligned, sim-ready)
```

The two example videos at [data/eval/sim_small.mp4](data/eval/sim_small.mp4)
and [data/eval/table_clean_small.mp4](data/eval/table_clean_small.mp4) are
included so you can dry-run the pipeline without going through stages A/B
yourself.

## Quickstart (assuming env is set up)

```bash
# Edit run_e2e.py to point at your two videos + object slugs/prompts.
# The defaults already point at data/eval/sim_small.mp4 in run_e2e_eval.py.

cd diorama
python run_e2e_eval.py
# → outputs/eval_method/final/scene_final.glb
```

The end-to-end run is ~30 min on a single A100/Blackwell-class GPU. The two
heavy stages are DA3 + 3DGS on the bg video (~10–15 min) and Hunyuan3D-2mv
per object (~3–5 min × N objects).

## Video preparation

Starting from a single RGB photo of your tabletop scene:

### 1. Generate a clean-background image
Use any multimodal "create image" model that takes an image + edit prompt.
Gemini's image-edit ("nano banana") works. Sample prompt:

> "Remove the objects on the tabletop, i.e., laptop, cup, and hammer, while
> leaving the table and background exactly the same."

(In principle you can first ask a VLM to enumerate the on-table objects to
remove. We just type them in for fast iteration.)

### 2. Generate two orbital videos
Use a video generation model on each of the two images (main + bg). Use the
*same* prompt for both, so the camera trajectories are comparable:

> A reference scan capture of a static tabletop scene. Treat the input image
> as a single frozen moment captured from a fully rigid 3D environment —
> whether the input depicts a real photograph or a rendered/simulated scene,
> the visual style of every output frame must exactly match the input image.
>
> A continuous 360° circular tracking shot: the camera physically travels
> clockwise along a fixed circular dolly track around the table, completing
> one full revolution at constant height and constant radius. Imagine a
> documentation operator walking smoothly in a circle around the table with
> a locked-down rig — the goal is faithful spatial coverage, not cinematic
> style.
>
> Every element of the scene is locked in place — the table, every object on
> it, the walls behind and around them, the floor, the ceiling. Only the
> camera's position changes.
>
> Object permanence is absolute: every object visible in the input image
> remains identical throughout — same shape, same position, same color,
> same materials, same count. No new objects appear. No objects are added,
> removed, duplicated, or modified. The scene contents are final.
>
> As the camera traverses its arc, the entire scene exhibits true 3D
> parallax. Background elements shift behind the foreground objects. Hidden
> sides of objects gradually come into view, then occlude again. The scene
> rotates relative to the camera path exactly as it would for a real
> walkaround in a rigid 3D environment.
>
> Appearance consistency is the highest priority: every frame must look like
> it came from the same source as the input image. Match the input's level
> of detail, texture sharpness, lighting style, color palette, and rendering
> quality precisely — neither more polished nor less. If the input looks
> photographic, frames look photographic; if the input looks rendered or
> simulated, frames look rendered or simulated in the same way. Do not
> stylize, beautify, smooth, or enhance.
>
> Visual style: faithful reproduction of the input image's appearance, sharp
> every-frame focus across the whole scene, deep depth of field, locked
> exposure, no lighting changes as the camera moves. No cinematic styling,
> no motion blur, no film grain, no color grading, no added atmospheric
> effects.

### 3. Crop any letterbox bars
Many video models output black bars on top/bottom or left/right. **Crop them
before running the pipeline** — DA3's pose estimation is severely degraded
by uniform black borders. Example with ffmpeg:

```bash
ffmpeg -i in.mp4 -vf "crop=iw:ih-2*Y:0:Y" out.mp4   # crop Y px off top/bottom
```

Use any video frame inspector to find the right crop box.

## Environment setup (cluster)

This was built on a specific cluster with these properties — adjust paths
for your machine.

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q (sm_120) on partition `gpu_a100` |
| CUDA toolkits | `/usr/local/cuda-12.9` (use this), `/usr/local/cuda` may symlink to 13.x — don't use that |
| Driver | recent enough for cu12.x |
| `/home/<user>` | small, often near-full → put nothing large here |
| `/work/<user>` | TBs free → use for env, caches, datasets, outputs |
| Sudo | available on worker nodes |

Two conda envs are required (separated because Hy3D pins older deps that
fight DA3's flash-attn build):

| Env | What it runs | Lives at |
|---|---|---|
| `diorama-pipeline` | DA3, 3DGS (gsplat), Open3D, MAtCha, target_pcds, ICP, finalize | `/work/<user>/.conda/envs/diorama-pipeline` |
| `diorama` | Hunyuan3D-2/2mv, SAM2, Grounded-DINO, OpenReal2Sim baseline | `/work/<user>/.conda/envs/diorama` |

`run_e2e.py` calls into both envs by absolute python path — no need to
activate one or the other manually.

### Cache locations (cluster-specific)
Set these before any model load (they're respected by HF / torch /
hy3dgen). The setup script writes them; in any new shell add to your
`.zshrc` / `.bashrc` or just export per-session:

```bash
export HF_HOME=/work/$USER/cache/huggingface
export TORCH_HOME=/work/$USER/cache/torch
export TORCH_EXTENSIONS_DIR=/work/$USER/cache/torch_extensions
export HY3DGEN_MODELS=/work/$USER/cache/hy3dgen
```

### One-shot setup

```bash
# 1) Clone with submodules (only Depth-Anything-3 — that's the only third-party
#    git dep).
git clone --recurse-submodules <repo-url> diorama
cd diorama

# 2) Build the two conda envs + system deps + checkpoints.
bash scripts/setup_env.sh              # ~30 min, idempotent (re-run on failure)
bash scripts/download_checkpoints.sh   # ~5 min

# 3) Sanity check
source /opt/miniconda/bin/activate /work/$USER/.conda/envs/diorama-pipeline
python -c "import torch, depth_anything_3, gsplat, open3d; print('pipeline env OK')"
```

What `scripts/setup_env.sh` does:

1. apt deps (build-essential, ffmpeg, libgl/libglu/etc., git-lfs)
2. CUDA toolkit detection (auto-picks `/usr/local/cuda-12.9` or `12.8`)
3. Creates `diorama-pipeline` env (Python 3.11, torch 2.7+cu128, DA3 editable install, gsplat, MAtCha, Open3D, trimesh)
4. Creates `diorama` env (Python 3.10, torch 2.7+cu128, Hy3D + texgen CUDA exts, SAM2 + Grounded-DINO, MoGe, MuJoCo, OpenReal2Sim deps)
5. Patches mega-sam (used by OR2S baseline) for torch ≥ 2.10 + Blackwell sm_120: `tensor.type()` → `tensor.scalar_type()`, gencode includes sm_120
6. Registers `OpenReal2Sim` + `ObjectClear` in the env via `.pth` files

### What about Docker?
The OpenReal2Sim repo ships a Dockerfile pinned to cu118 + torch 2.5.1.
**That doesn't run on Blackwell GPUs (sm_120)** without a non-trivial port
(cu128 wheels for xformers, torch-scatter, kaolin, etc.). We use conda
directly — faster to iterate, the cluster has sudo + a CUDA 12.x toolkit,
and we'd be fighting the same dep pins inside Docker anyway.

### OpenReal2Sim baseline
The `diorama` conda env is compatible with OpenReal2Sim so you can run their
pipeline on the same input image for direct comparison. SAM2 + Hunyuan3D-2
are already set up by us (OR2S can use the same Python imports). The only
OR2S-specific bits are `mega-sam` (their video pose backend; we use DA3) and
`ObjectClear` (background inpainter).

To enable: clone OR2S separately, then re-run setup with `OPENREAL2SIM=...`:

```bash
git clone --recurse-submodules https://github.com/PointsCoder/OpenReal2Sim.git
export OPENREAL2SIM=$PWD/OpenReal2Sim

OPENREAL2SIM=$OPENREAL2SIM bash scripts/setup_env.sh           # patches mega-sam
bash scripts/download_checkpoints.sh --or2s                    # RAFT + DA-v1
```

Then `cd $OPENREAL2SIM && python openreal2sim/preprocess/preprocess_manager.py --key_name <key>`. See [CLAUDE.md](CLAUDE.md) for the full step-by-step.

## Repo layout

```
diorama/
├── README.md                # this file
├── CLAUDE.md                # project plan (course context)
├── pipeline/                # the 8 stage modules
│   ├── da3.py               # video → depth + pose + (optional gs_ply)
│   ├── gs_mesh.py           # gs_ply → TSDF bg mesh
│   ├── sam_masks.py         # Grounded-DINO + SAM2-video per-object masks
│   ├── object_meshes.py     # 4-view spread → Hy3D-2mv shape + Paint
│   ├── target_pcds.py       # mask × pts3d → per-object 3D pointcloud
│   ├── target_pcds_tsdf.py  # alt: TSDF-fused per-object surface
│   ├── icp_place.py         # Sim3 ICP, source-mesh → target-pcd
│   └── finalize.py          # gravity-up + table crop + lift
├── eval/                    # synthetic-scene eval harness
│   ├── synth_scene.py       # render GT scene + held-out test views
│   ├── metrics.py           # CD, F-score, IoU, masked SSIM
│   ├── run_eval.py          # method outputs vs GT
│   ├── render_back_compare.py  # diagnostic: re-render world cloud per pose
│   └── colorize_pcd.py      # diagnostic: color cloud by mask category
├── data/eval/               # example inputs (videos + GT object meshes)
│   ├── sim_small.mp4        # main orbit video, ~8 s
│   └── table_clean_small.mp4  # bg orbit video, ~8 s
├── run_e2e.py               # production driver
├── run_e2e_eval.py          # eval driver, points at data/eval/
├── scripts/
│   ├── setup_env.sh         # build conda envs + system deps
│   └── download_checkpoints.sh  # SAM2, DA, RAFT weights
└── third_party/             # all 3 are git submodules
    ├── Depth-Anything-3/    # pose-free MVS
    ├── Grounded-SAM-2/      # bundles SAM2 source + configs
    └── Hunyuan3D-2/         # shape DiT + paint diffusion (CUDA exts)
```

## Eval

`eval/synth_scene.py` builds a GT scene with known camera poses and per-object
meshes. `eval/run_eval.py` compares method outputs to it via:

- **3D**: chamfer distance + F-score @ 5/10/20 mm, after Sim3 ICP alignment
- **2D**: silhouette IoU + masked SSIM at held-out test views

For real-world qualitative eval, just run `run_e2e.py` on a real photo and
visualize the resulting `scene_final.glb`.

## Known limitations

- **Diffusion video temporal inconsistency** — current video models (incl.
  Veo, Sora, Wan) do not strictly enforce rigid scenes; objects may
  micro-warp between frames. DA3's pose estimation accumulates drift across
  the orbit. Real-photo videos work better than diffusion-generated.
- **Black letterbox bars** seriously degrade DA3. Always crop before the
  pipeline.
- **Mesh placement is rigid + uniform scale**: ICP recovers Sim3 only.
  ~1–5 cm centre offset is typical when source mesh proportions don't
  exactly match the target points.
- **Hunyuan3D-2mv does not work for backgrounds** — the model is trained on
  isolated objects. We use the 3DGS TSDF mesh + tabletop crop for bg.
