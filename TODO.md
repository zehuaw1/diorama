# Diorama TODO

## Core philosophy (read first)

The point of this project is to test whether a **general** image-to-video
diffusion model — the kind trained on internet video, no special
camera-conditioning, no scene-specific control signals — is enough to
power a real2sim pipeline. The framing is the same as LLMs in Vincent's
*Bitter Lesson* style: scale + general models eventually beat
hand-engineered conditioning, even when the hand-engineered thing looks
better today.

**Concretely, this means rejecting these tempting shortcuts:**

- ❌ Camera-conditioned video models (Stable Video 4D, MotionCtrl,
  CameraCtrl, etc.) — they sidestep the question we're asking.
- ❌ Pre-baked camera trajectories fed to the video model — same reason.
- ❌ NeRF / 3DGS-trained-from-images-with-known-poses pipelines — they
  assume the pose problem is solved upstream; we want to test whether a
  general video model + pose-free MVS can solve it.
- ❌ Bypassing pose estimation by feeding GT poses to DA3 on the synthetic
  eval — that breaks the test of the actual hypothesis.

**What is on the table:**

- ✅ Any general-purpose image-to-video model (Wan, CogVideoX, Veo, Sora,
  Gemini, etc.) — judged by what they output, not how they were trained.
- ✅ Pose-free MVS on whatever those models produce (DA3, VGGT, COLMAP).
- ✅ Multimodal models for ancillary edits (e.g. Gemini "create image" for
  the bg-removed image — that's image editing, not the video stage).
- ✅ Post-hoc constraints on DA3's output that exploit *generic priors* the
  video should satisfy (static scene, smooth camera path, loop closure) —
  this is regularization on noisy outputs, not pose conditioning on the
  generator.

**Important:** ALWAYS keep the core philosophy in mind - this is too new for claude code, it will often give tempting but out-of-scope suggestions.

## Immediate: play with video models

I didn't iterate much on the video model prompt for camera orbits, since veo only let's me generate 3 videos per day. But the current version should work well enough.

## Immediate: quantitative eval vs OpenReal2Sim baseline

### What we observe qualitatively

Three concrete advantages of the video-based approach over OR2S, all visible
in side-by-side renders:

1. **Better overall scene geometry.** The video model gives DA3 multi-view
   evidence, so the reconstructed scene has correct relative depths between
   objects and the table. OR2S (single-image MoGe) only sees the visible
   front surfaces and fudges the rest.

2. **Better background mesh.** OR2S inpaints the bg under the objects from a
   single image — gets a 2.5D plane fit. Our pipeline gets two videos (full
   scene + clean-bg orbit), so the bg mesh actually contains what's *behind*
   each object. The "lift the objects to see under" property comes from the
   bg video being a separate generation; right now we use Gemini "create
   image" → video model rather than a single advanced video model that
   could do this end-to-end. Document the workflow even though it splits
   into two model calls.

3. **More complete object meshes.** When an object is partially clipped at
   the input image boundary (e.g. the food container in the in-the-wild
   scene we tested), OR2S can only feed the visible crop into Hy3D and gets
   a truncated mesh. With a video orbit, SAM2 tracks the object across
   frames and we can feed multi-view crops into Hy3D-2mv that include
   sides/top that were off-screen in the static input. **The mesh quality
   per se is not better — Hy3D is already SOTA for the surface itself; what
   improves is mesh completeness / coverage.**

These qualitative findings drive the metric design. So it will be different from what we originally proposed.

### Why it is hard to do the obvious sim-GT eval

Tested it, doesn't work: video diffusion on synthetic-rendered input gives
DA3 nothing to track (huge untextured surfaces, inter-frame warping). We
measured 50–65 cm pose drift on `sim_small.mp4` vs 1–15 cm on a real-photo
video. Sim eval is dead until we either (a) add convincing texture/grain
to synthetic videos before diffusion or (b) feed GT poses to DA3 via the
API hook (which defeats the pose-free hypothesis test).

So the real-world eval below is the only viable path for now. (But, you can and should also try the sim eval!)

### Proposed methodology

**Setup per scene:**
1. Take **one input photo** of a real tabletop scene. Run both methods on it.
   - Ours: photo → Gemini-image bg removal → two video-diffusion videos →
     `run_e2e.py` → `final/scene_final.glb`
   - OR2S: photo → preprocess → segmentation → recon_agent →
     `simulation/scene_optimized.glb`
2. Capture **GT data**: a separate video (or set of photos) physically
   walked around the *same static* scene. ~30 s, ~360°. This is just a
   real-world recording — DA3 handles real video well.
3. Run DA3 on the GT video to get per-frame poses + intrinsics. These
   become our **GT camera trajectory**. (Alternative: COLMAP if DA3 ever
   diverges; DA3 should fine for real video. However, caveat: this pipeline is very close to our method, so it might give us a large advantage over OR2S.)
4. Extract N representative frames from the GT video (e.g. 16, evenly
   spaced in azimuth). Each gives a (image, pose, K) triple.

**Per-method, per-scene metrics:**
For each method's reconstructed scene mesh and each held-out GT frame:
1. Render the method's full scene from that frame's `(K, c2w)`.
2. Compare to the GT image:
   - **Silhouette IoU** of each object (use SAM2 on GT image to get a GT
     silhouette per object, mask method's render likewise). Captures
     object-presence and rough shape.
   - **Masked LPIPS / SSIM** of the rendered RGB vs GT, restricted to the
     scene foreground (drop sky/floor that DA3 may not have reconstructed
     well).
   - **Depth MAE** if we trust DA3-estimated depth from the GT video as a
     pseudo-GT depth — easy to add, may be noisy.

These metrics target each observation:
- **(1) Overall geometry** ← masked LPIPS/SSIM at novel views (not the
  input view). Wrong-depth surfaces at novel views show up as occlusion /
  parallax mismatches.
- **(2) Bg mesh** ← run the comparison with object masks subtracted, so we
  measure only the bg region. Dense LPIPS on bg-only masked region.
- **(3) Object completeness** ← silhouette IoU per object, and explicitly
  flag objects that were clipped in the input view: their IoU at "around
  the back" frames is the headline number.

**Aggregation:**
- Per-scene mean metric across ~16 held-out frames
- Across 3–5 real scenes for the report

- **GT video pose-estimation noise.** DA3 on the GT video has its own
  drift (smaller than diffusion, but real). The reported metrics are then
  upper-bounded by the GT pose quality. Sanity check: render the GT video's
  own per-frame DA3 cloud through neighbouring poses and verify alignment;
  if drift is small enough (<2 cm) we're fine.

- **Object identity matching across methods.** OR2S names objects by
  detection order (`2_laptop`, `3_mug`, ...). Make sure the slug matching
  in `run_eval.py` is robust if order differs.

- **OR2S can fail entirely** (NaN meshes from MoGe inf-depth). Document this
  as a failure mode of the baseline rather than skipping the scene.

- **What counts as the "input view" for OR2S?** OR2S takes one image; for
  ours that same image was the prompt to the video model. To be fair, both
  methods should be evaluated at the *same set of held-out novel views*,
  with the input view excluded from scoring (or scored separately as a
  trivial check).

## Stretch: MuJoCo scene export + physical params

Convert the reconstructed meshes into a MuJoCo MJCF scene with per-object
rigid bodies, collision geometry, and physical parameters. **Not on the
critical path for the core philosophy test** — this is for a cool end-to-end
demo (input photo → physics-sim-ready scene a robot can interact with),
parallel to the headline metrics-vs-OR2S comparison.

What's needed:

- [ ] **Per-object collision geometry**: run CoACD on each Hy3D mesh to get
      a convex decomposition. Already a planned pipeline stage; just not
      wired into `run_e2e.py`.
- [ ] **Per-object physical params**: prompt a VLM (Gemini, GPT-4V) with the
      object crop + class label, ask for plausible mass / friction /
      restitution / material. Write a small JSON schema, validate ranges.
- [ ] **MJCF emitter**: take the gravity-aligned scene + per-object meshes
      + collision decomp + params, write `scene.xml` with one `<body>` per
      object, table as a static body, Franka Panda as the manipulator.
      Existing `mujoco` Python bindings make this a templating job, not a
      physics engineering job.
- [ ] **Settle-stability check** (cheap demo metric): run 2 s of MuJoCo
      simulation; flag any inter-penetrations or objects that fall through
      the table.
- [ ] **Scripted top-down grasp** (richer demo metric): simple RRT or
      hand-coded approach to each object, score success rate over 10 seeds.

Deferred because: (a) failure here doesn't invalidate the core hypothesis,
(b) the geometry work has to land first, (c) this is the kind of thing a
single weekend of integration work can produce once the meshes are good.

## Future work (not blocking)

- Inverse pipeline test: take a GT photo, run our method, render at the GT
  camera and compute pixel-level diff. Adds a stronger numeric metric than
  IoU/LPIPS.
- Robot-task downstream metric: import scene into MuJoCo + scripted grasp,
  measure success rate. Mentioned in CLAUDE.md but not yet wired up.
- Failure-mode gallery for the blog: scenes where diffusion breaks rigidity,
  scenes where SAM misses an object, scenes where both methods agree.
