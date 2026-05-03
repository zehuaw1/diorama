"""Synthetic tabletop scene generator → rendered input image + held-out
multi-view test set + GT meshes + GT camera poses + per-object masks.

Produces a directory layout that the eval driver consumes:
    <out_dir>/
        gt_meshes/<slug>.glb            ground-truth per-object mesh (in scene frame)
        gt_meshes/table.glb             ground-truth bg
        views/input.png                 the single image both methods see as input
        views/<i:04d>.png               held-out test views (i = 0..N-1)
        masks/<slug>/<i:04d>.png        per-object binary mask at each view
        masks/table/<i:04d>.png         table mask (all non-object pixels in front of bg)
        cameras.json                    {input, views[i]: {K, c2w}}; OpenCV convention
        scene.json                      object slugs, GT placements, scene metadata

Conventions:
    World frame: +Z up (gravity-aligned), table at z=0.
    Cameras: OpenCV (X right, Y down, Z forward into scene).

Usage:
    python -m eval.synth_scene <out_dir> [--n-views 16]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from pytorch3d.renderer import (
    MeshRasterizer, MeshRenderer, RasterizationSettings, BlendParams,
    SoftPhongShader, PointLights, AmbientLights, TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


# ─── Procedural objects (gravity-aligned: bottom at z=0, +Z up) ──────────────
def build_objects(custom_meshes: dict[str, Path] | None = None,
                  slugs: list[str] | None = None) -> dict[str, trimesh.Trimesh]:
    """Returns dict slug → trimesh, each with **bottom at z=0**.

    If `custom_meshes` is given (slug → mesh-file path), the provided file
    replaces the procedural primitive for that slug. Auto-aligned:
      • centered horizontally (xy at object centroid)
      • z-shifted so the lowest vertex sits at z=0
      • re-scaled so the longest dimension fits within `target_size` (m).

    If `slugs` is given, only those slugs are returned.
    """
    target_size = {"laptop": 0.36, "bottle": 0.22, "mug": 0.11, "box": 0.18,
                   "hammer": 0.30}
    if slugs is None:
        slugs = ["laptop", "bottle", "mug", "box"]

    objs: dict[str, trimesh.Trimesh] = {}

    def _bake_uv_texture_to_vertex_colors(m: trimesh.Trimesh,
                                           obj_path: Path | None = None) -> bool:
        """If `m` has a texture + UVs, sample texture at each UV → set
        vertex colors in-place. Returns True if successful.

        For GSO-style packages where the texture lives at
        `<root>/materials/textures/texture.png` (NOT next to the OBJ), we
        also try that fallback location."""
        try:
            tv = getattr(m.visual, "uv", None)
            mat = getattr(m.visual, "material", None)
            tex = None
            if mat is not None:
                tex = (getattr(mat, "baseColorTexture", None)
                       or getattr(mat, "image", None))
            if tex is None and obj_path is not None:
                # GSO fallback: ../materials/textures/texture.png
                gso_tex = obj_path.parent.parent / "materials" / "textures" / "texture.png"
                if gso_tex.exists():
                    from PIL import Image as _PIL
                    tex = _PIL.open(str(gso_tex)).convert("RGB")
            if tv is None or tex is None:
                return False
            arr = np.asarray(tex.convert("RGB"))
            H, W = arr.shape[:2]
            u = (tv[:, 0] * W).astype(np.int64) % W
            v = ((1.0 - tv[:, 1]) * H).astype(np.int64) % H  # OBJ UV: v from bottom
            cols = arr[v, u]
            cols = np.concatenate([cols, np.full((len(cols), 1), 255, dtype=np.uint8)],
                                  axis=1)
            m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=cols)
            return True
        except Exception as e:
            print(f"  [bake_tex] failed: {e}")
            return False

    def _ground(m: trimesh.Trimesh, *, max_dim: float,
                color: tuple[int, int, int], force_color: bool = True,
                obj_path: Path | None = None):
        """Place mesh with bottom at z=0, centered xy, scaled so longest dim = max_dim.
        force_color=True overrides any existing vertex colors with the procedural
        hue. For real-mesh files we bake UV-textures to vertex colors instead."""
        bb_min, bb_max = m.bounds
        ext = bb_max - bb_min
        s = max_dim / max(ext.max(), 1e-9)
        m.apply_scale(s)
        bb_min, bb_max = m.bounds
        m.apply_translation([-(bb_min[0] + bb_max[0]) / 2,
                             -(bb_min[1] + bb_max[1]) / 2,
                             -bb_min[2]])
        if force_color:
            m.visual = trimesh.visual.ColorVisuals(
                mesh=m, vertex_colors=np.tile(list(color) + [255], (len(m.vertices), 1)))
        else:
            ok = _bake_uv_texture_to_vertex_colors(m, obj_path=obj_path)
            if not ok:
                m.visual = trimesh.visual.ColorVisuals(
                    mesh=m, vertex_colors=np.tile(list(color) + [255], (len(m.vertices), 1)))
        return m

    custom = custom_meshes or {}

    # ── laptop (procedural fallback: base + correctly rotated screen) ──
    if "laptop" not in slugs:
        pass
    elif "laptop" in custom:
        m = trimesh.load(str(custom["laptop"]), force="mesh", process=False)
        objs["laptop"] = _ground(m, max_dim=target_size["laptop"], color=(180, 180, 200),
                                 force_color=False, obj_path=custom["laptop"])
    else:
        base = trimesh.creation.box(extents=[0.30, 0.22, 0.02])
        # base in canonical: bottom at z=0
        base.apply_translation([0, 0, 0.01])
        # screen: build at hinge (back edge of base), tilted UP and BACKWARD by 15°
        # hinge axis = +X; rotate +Z (up) → +Z+small +Y backward
        screen = trimesh.creation.box(extents=[0.30, 0.18, 0.02])
        # Move screen so its bottom edge is at hinge (y=+0.11, z=0.02), rest extends UP
        screen.apply_translation([0, 0.10, 0.10])  # tentative — will be pivoted
        # Pivot so the bottom-front edge lies at the hinge
        # Easier approach: build vertically-standing screen, then tilt
        screen2 = trimesh.creation.box(extents=[0.30, 0.02, 0.18])  # x=width, y=thickness, z=height
        screen2.apply_translation([0, 0.11, 0.11])  # behind base, bottom at hinge height
        # Tilt 15° back around X axis at the hinge (y=0.11, z=0.02)
        R = trimesh.transformations.rotation_matrix(np.deg2rad(-15), [1, 0, 0],
                                                    point=[0, 0.11, 0.02])
        screen2.apply_transform(R)
        laptop = trimesh.util.concatenate([base, screen2])
        objs["laptop"] = _ground(laptop, max_dim=target_size["laptop"], color=(200, 200, 220))

    # ── bottle ──
    if "bottle" not in slugs:
        pass
    elif "bottle" in custom:
        m = trimesh.load(str(custom["bottle"]), force="mesh", process=False)
        objs["bottle"] = _ground(m, max_dim=target_size["bottle"], color=(60, 200, 220),
                                 force_color=False, obj_path=custom["bottle"])
    else:
        body = trimesh.creation.cylinder(radius=0.04, height=0.20, sections=32)
        body.apply_translation([0, 0, 0.10])
        cap = trimesh.creation.cylinder(radius=0.03, height=0.03, sections=24)
        cap.apply_translation([0, 0, 0.20 + 0.015])
        bottle = trimesh.util.concatenate([body, cap])
        objs["bottle"] = _ground(bottle, max_dim=target_size["bottle"], color=(60, 200, 220))

    # ── mug ──
    if "mug" not in slugs:
        pass
    elif "mug" in custom:
        m = trimesh.load(str(custom["mug"]), force="mesh", process=False)
        objs["mug"] = _ground(m, max_dim=target_size["mug"], color=(200, 80, 80),
                              force_color=False, obj_path=custom["mug"])
    else:
        body = trimesh.creation.cylinder(radius=0.04, height=0.10, sections=32)
        body.apply_translation([0, 0, 0.05])
        handle = trimesh.creation.torus(0.035, 0.008, major_sections=24, minor_sections=12)
        # Rotate torus to be vertical (handle goes up-down on side)
        Rh = trimesh.transformations.rotation_matrix(np.deg2rad(90), [1, 0, 0])
        handle.apply_transform(Rh)
        handle.apply_translation([0.05, 0, 0.05])
        mug = trimesh.util.concatenate([body, handle])
        objs["mug"] = _ground(mug, max_dim=target_size["mug"], color=(200, 80, 80))

    # ── box ──
    if "box" not in slugs:
        pass
    elif "box" in custom:
        m = trimesh.load(str(custom["box"]), force="mesh", process=False)
        objs["box"] = _ground(m, max_dim=target_size["box"], color=(220, 200, 100),
                              force_color=False, obj_path=custom["box"])
    else:
        box = trimesh.creation.box(extents=[0.18, 0.12, 0.10])
        box.apply_translation([0, 0, 0.05])
        objs["box"] = _ground(box, max_dim=target_size["box"], color=(220, 200, 100))

    # ── hammer ──
    if "hammer" not in slugs:
        pass
    elif "hammer" in custom:
        m = trimesh.load(str(custom["hammer"]), force="mesh", process=False)
        objs["hammer"] = _ground(m, max_dim=target_size["hammer"],
                                 color=(80, 80, 80), force_color=False,
                                 obj_path=custom["hammer"])
    else:
        # crude proxy: handle (long thin cylinder) + head (small box)
        handle = trimesh.creation.cylinder(radius=0.012, height=0.26, sections=16)
        handle.apply_translation([0, 0, 0.13])
        Rh = trimesh.transformations.rotation_matrix(np.deg2rad(90), [0, 1, 0])
        handle.apply_transform(Rh)
        head = trimesh.creation.box(extents=[0.07, 0.03, 0.04])
        head.apply_translation([0.13, 0, 0.02])
        hammer = trimesh.util.concatenate([handle, head])
        objs["hammer"] = _ground(hammer, max_dim=target_size["hammer"],
                                 color=(80, 80, 80))

    return objs


def build_table(extent: float = 1.4) -> trimesh.Trimesh:
    """Flat square quad at z=0 — single planar face so the top normal is
    exactly (0,0,1) everywhere (no per-corner normal averaging)."""
    h = extent / 2
    verts = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    table = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    table.visual.vertex_colors = np.tile([240, 235, 220, 255], (len(table.vertices), 1))
    return table


def build_walls(scene_radius: float = 2.0, wall_height: float = 1.6,
                wall_z: float = -0.3) -> trimesh.Trimesh:
    """A few backdrop walls (so renders aren't just floating objects)."""
    floor = trimesh.creation.box(extents=[scene_radius * 4, scene_radius * 4, 0.02])
    floor.apply_translation([0, 0, wall_z - 0.01])
    floor.visual.vertex_colors = np.tile([90, 90, 90, 255], (len(floor.vertices), 1))
    return floor


def place_objects(objs: dict[str, trimesh.Trimesh]):
    """Fixed deterministic layout on the table top. Slugs not in this dict
    fall back to evenly-spaced positions in a horizontal arc."""
    base_placements = {
        "laptop":  np.array([0.00, -0.05, 0.00]),   # center
        "bottle":  np.array([-0.30, 0.10, 0.00]),
        "mug":     np.array([-0.25, 0.10, 0.00]),   # left of laptop
        "box":     np.array([0.30, 0.20, 0.00]),
        "hammer":  np.array([0.35, -0.15, 0.00]),   # right of laptop, just clear of base
    }
    placements: dict[str, np.ndarray] = {}
    fallback_x = -0.4
    placed = {}
    for slug, m in objs.items():
        if slug in base_placements:
            placements[slug] = base_placements[slug]
        else:
            placements[slug] = np.array([fallback_x, 0.0, 0.00]); fallback_x += 0.25
        m2 = m.copy()
        m2.apply_translation(placements[slug])
        placed[slug] = m2
    return placed, placements


# ─── Cameras ────────────────────────────────────────────────────────────────
def build_cameras(n_views: int = 16, *,
                  radius: float = 1.4, height: float = 1.0,
                  look_at: np.ndarray = np.zeros(3)) -> tuple[np.ndarray, np.ndarray]:
    """Returns (K (3,3), poses (N, 4, 4) cam-to-world). All cameras orbit at
    constant height + radius around look_at, evenly spaced in azimuth."""
    fx = fy = 950.0; cx, cy = 480.0, 360.0; W, H = 960, 720
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    poses = []
    for i in range(n_views):
        az = 2 * np.pi * i / n_views
        cam_pos = look_at + np.array([radius * np.cos(az), radius * np.sin(az), height])
        # OpenCV: cam looks along +z_cam toward look_at; +x_cam right; +y_cam down
        forward = look_at - cam_pos; forward /= np.linalg.norm(forward)
        # World up = +z; camera y is "down", so y_cam = -world_up projected to cam plane
        world_up = np.array([0, 0, 1.0])
        right = np.cross(forward, world_up); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        R_cw = np.stack([right, down, forward], axis=1)  # cam-to-world rotation
        c2w = np.eye(4)
        c2w[:3, :3] = R_cw; c2w[:3, 3] = cam_pos
        poses.append(c2w)
    return K, (W, H), np.stack(poses, axis=0)


def build_input_camera(*, radius: float = 1.4, height: float = 1.0,
                       n_views: int = 16, view_idx: int = 11
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Input photo = the orbit's view_idx pose. Same intrinsics as the orbit
    so the input is held-in (a single 'photo' from the same camera setup)."""
    fx = fy = 950.0; cx, cy = 480.0, 360.0; W, H = 960, 720
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    az = 2 * np.pi * view_idx / n_views
    cam_pos = np.array([radius * np.cos(az), radius * np.sin(az), height])
    forward = -cam_pos; forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R_cw = np.stack([right, down, forward], axis=1)
    c2w = np.eye(4); c2w[:3, :3] = R_cw; c2w[:3, 3] = cam_pos
    return K, (W, H), c2w


# ─── Rendering via PyTorch3D ───────────────────────────────────────────────
def trimesh_to_pt3d(meshes: list[trimesh.Trimesh]) -> Meshes:
    """Concatenate list of trimeshes into one PyTorch3D Meshes (single mesh)."""
    Vs, Fs, Cs = [], [], []
    voff = 0
    for m in meshes:
        v = np.asarray(m.vertices, dtype=np.float32)
        f = np.asarray(m.faces, dtype=np.int64) + voff
        if hasattr(m.visual, "vertex_colors") and m.visual.vertex_colors is not None:
            c = np.asarray(m.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
        else:
            c = np.full((len(v), 3), 0.7, dtype=np.float32)
        Vs.append(v); Fs.append(f); Cs.append(c)
        voff += len(v)
    V = np.concatenate(Vs); F = np.concatenate(Fs); C = np.concatenate(Cs)
    verts_t = torch.tensor(V, dtype=DTYPE, device=DEVICE)
    faces_t = torch.tensor(F, dtype=torch.int64, device=DEVICE)
    tex = TexturesVertex(verts_features=torch.tensor(C, dtype=DTYPE, device=DEVICE).unsqueeze(0))
    return Meshes(verts=[verts_t], faces=[faces_t], textures=tex)


def make_camera(K: np.ndarray, c2w: np.ndarray, image_hw: tuple[int, int]):
    """OpenCV cam → PyTorch3D camera."""
    H, W = image_hw
    w2c = np.linalg.inv(c2w)
    R = torch.tensor(w2c[:3, :3], dtype=DTYPE, device=DEVICE).unsqueeze(0)
    T = torch.tensor(w2c[:3, 3], dtype=DTYPE, device=DEVICE).unsqueeze(0)
    K_t = torch.tensor(K, dtype=DTYPE, device=DEVICE).unsqueeze(0)
    img_size = torch.tensor([[H, W]], dtype=torch.float32, device=DEVICE)
    return cameras_from_opencv_projection(R=R, tvec=T, camera_matrix=K_t, image_size=img_size)


def render_scene(meshes_to_render: list[trimesh.Trimesh], K: np.ndarray,
                 c2w: np.ndarray, image_hw: tuple[int, int], *, silhouette: bool = False) -> np.ndarray:
    """Returns RGB uint8 (H, W, 3) — or silhouette uint8 (H, W) if silhouette=True."""
    H, W = image_hw
    cam = make_camera(K, c2w, image_hw)
    raster = RasterizationSettings(image_size=(H, W), blur_radius=0.0,
                                   faces_per_pixel=1, perspective_correct=True, bin_size=0)
    rasterizer = MeshRasterizer(cameras=cam, raster_settings=raster)
    mesh = trimesh_to_pt3d(meshes_to_render)
    fragments = rasterizer(mesh)
    if silhouette:
        # Any face hit at faces_per_pixel=1 → pixel is opaque
        sil = (fragments.pix_to_face[..., 0] >= 0).cpu().numpy().astype(np.uint8) * 255
        return sil[0]
    # Soft, mostly-ambient lighting from straight above. View-independent
    # (no specular) so the same surface looks the same from every camera.
    lights = PointLights(
        device=DEVICE, location=[[0.0, 0.0, 3.0]],
        ambient_color=((0.75, 0.75, 0.75),),
        diffuse_color=((0.25, 0.25, 0.25),),
        specular_color=((0.0, 0.0, 0.0),),
    )
    blend = BlendParams(background_color=(0.7, 0.75, 0.78))
    shader = SoftPhongShader(device=DEVICE, cameras=cam, lights=lights, blend_params=blend)
    rgb = shader(fragments, mesh, cameras=cam)
    rgb = (rgb[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return rgb


# ─── Driver ────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n-views", type=int, default=16)
    ap.add_argument("--mesh", action="append", default=[],
                    help="slug=path.{glb,obj,...} to override a procedural primitive. "
                         "Built-in slugs: laptop, bottle, mug, box, hammer.")
    ap.add_argument("--slug", action="append", default=[],
                    help="Which slugs to include (default: laptop, bottle, mug, box). "
                         "Pass multiple times to specify a custom set.")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "gt_meshes").mkdir(exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)

    custom = {}
    for spec in args.mesh:
        slug, p = spec.split("=", 1)
        custom[slug.strip()] = Path(p.strip())
        print(f"[mesh override] {slug} → {p}")

    # 1. Build + place geometry
    slugs = args.slug or None
    objs = build_objects(custom_meshes=custom, slugs=slugs)
    print(f"[scene] objects: {list(objs.keys())}")
    placed, placements = place_objects(objs)
    table = build_table(extent=1.4)
    floor = None  # drop the floor; BG color shows through table edges

    # 2. Save GT meshes (in scene frame)
    table.export(str(out / "gt_meshes/table.glb"))
    for slug, m in placed.items():
        m.export(str(out / f"gt_meshes/{slug}.glb"))
    print(f"[gt_meshes] wrote {len(placed)} object meshes + table.glb")

    # Also save a unified scene GLB containing everything for visual sanity
    scene_combined = trimesh.Scene()
    scene_combined.add_geometry(table, node_name="table")
    for slug, m in placed.items():
        scene_combined.add_geometry(m, node_name=slug)
    scene_combined.export(str(out / "gt_meshes/scene_full.glb"))
    print(f"[gt_meshes] wrote unified scene_full.glb (table + {len(placed)} objects)")

    # 3. Build cameras
    K_in, (W_in, H_in), c2w_in = build_input_camera()
    K_test, (W_test, H_test), poses_test = build_cameras(n_views=args.n_views)
    cams_meta = {
        "image_size": [H_test, W_test], "K_intrinsics": K_test.tolist(),
        "input": {"c2w": c2w_in.tolist(), "image_size": [H_in, W_in],
                  "K": K_in.tolist()},
        "views": [{"index": i, "c2w": poses_test[i].tolist()} for i in range(args.n_views)],
    }
    (out / "cameras.json").write_text(json.dumps(cams_meta, indent=2))

    # 4. Render input image
    all_meshes = ([floor] if floor is not None else []) + [table] + list(placed.values())
    rgb_in = render_scene(all_meshes, K_in, c2w_in, (H_in, W_in))
    Image.fromarray(rgb_in).save(out / "views/input.png")
    print(f"[input] views/input.png  ({W_in}x{H_in})")

    # 5. Render held-out test views + per-object masks
    for slug in placed:
        (out / f"masks/{slug}").mkdir(exist_ok=True)
    (out / "masks/table").mkdir(exist_ok=True)

    for i in range(args.n_views):
        c2w = poses_test[i]
        rgb = render_scene(all_meshes, K_test, c2w, (H_test, W_test))
        Image.fromarray(rgb).save(out / f"views/{i:04d}.png")
        # Per-object silhouettes
        for slug, m in placed.items():
            sil = render_scene([m], K_test, c2w, (H_test, W_test), silhouette=True)
            Image.fromarray(sil, mode="L").save(out / f"masks/{slug}/{i:04d}.png")
        # Table mask = "bg-only" (excluding objects) for bg evaluation
        bg_meshes = ([floor] if floor is not None else []) + [table]
        sil_full = render_scene(bg_meshes, K_test, c2w, (H_test, W_test), silhouette=True)
        # Subtract any object pixel:
        sil_obj = np.zeros_like(sil_full)
        for slug, m in placed.items():
            so = render_scene([m], K_test, c2w, (H_test, W_test), silhouette=True)
            sil_obj = np.maximum(sil_obj, so)
        bg_only = np.where(sil_obj > 0, 0, sil_full).astype(np.uint8)
        Image.fromarray(bg_only, mode="L").save(out / f"masks/table/{i:04d}.png")
        if (i + 1) % 4 == 0 or i == args.n_views - 1:
            print(f"[views] rendered {i+1}/{args.n_views}")

    # 6. Scene metadata
    (out / "scene.json").write_text(json.dumps({
        "objects": list(placed.keys()),
        "placements": {k: v.tolist() for k, v in placements.items()},
        "n_views": args.n_views,
        "world_frame": "z-up, table at z=0",
        "camera_convention": "OpenCV",
    }, indent=2))

    print(f"\n[done] synthetic eval scene at {out}")


if __name__ == "__main__":
    main()
