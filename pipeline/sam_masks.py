"""Grounded-DINO + SAM2-video → per-frame object masks for each text prompt.

CLI usage (run with diorama-pipeline env):
    python -m pipeline.sam_masks <frames_dir> <out_dir> \\
        --object 'laptop|laptop computer.' \\
        --object 'bottle|plastic water bottle.' \\
        --table 'wooden tabletop.'

Inputs:
    frames_dir/<i:06d>.png  (or .jpg)   DA3-extracted frames (must be .jpg/.png;
                                        SAM2-video predictor needs JPGs in folder)

Outputs:
    out_dir/<slug>/masks/<i:06d>.png    binary mask per frame, mask area > 0.5%
    out_dir/<slug>/meta.json            prompt used + frame0 bbox

The first detection picks the highest-confidence box for object prompts; for the
table prompt picks the LARGEST detected box (table is big).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# SAM2 + configs from our local third_party submodule. Override via
# DIORAMA_GSAM_ROOT if you keep Grounded-SAM-2 somewhere else.
GSAM_ROOT = Path(os.environ.get(
    "DIORAMA_GSAM_ROOT",
    str(Path(__file__).resolve().parent.parent / "third_party/Grounded-SAM-2")))
sys.path.append(str(GSAM_ROOT))

from sam2.build_sam import build_sam2, build_sam2_video_predictor   # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor             # noqa: E402
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection  # noqa: E402

SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_CKPT = GSAM_ROOT / "checkpoints/sam2.1_hiera_large.pt"
DINO_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _detect_box(rgb, prompt, dino_proc, dino_model, *, box_thr: float = 0.30,
                text_thr: float = 0.25, biggest: bool = False):
    batch = dino_proc(images=[rgb], text=prompt, return_tensors="pt")
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    with torch.no_grad():
        out = dino_model(pixel_values=batch["pixel_values"], input_ids=batch["input_ids"],
                         attention_mask=batch.get("attention_mask"))
    res = dino_proc.post_process_grounded_object_detection(
        out, batch["input_ids"], box_thr, text_thr,
        target_sizes=[rgb.shape[:2]])[0]
    if res["boxes"].numel() == 0:
        return None
    boxes = res["boxes"].cpu().numpy()
    if biggest:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        idx = int(np.argmax(areas))
    else:
        idx = int(torch.argmax(res["scores"]).item())
    return boxes[idx].astype(int)


def _to_jpg_dir(frame_dir: Path) -> Path:
    """SAM2 video predictor wants a folder of .jpg files. If frame_dir has
    PNGs, convert to a temp jpg folder."""
    jpgs = sorted(frame_dir.glob("*.jpg"))
    if jpgs:
        return frame_dir
    pngs = sorted(frame_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"no jpg/png in {frame_dir}")
    tmp = Path(tempfile.mkdtemp(prefix="sam_jpgs_"))
    for p in pngs:
        Image.open(p).convert("RGB").save(tmp / (p.stem + ".jpg"), quality=95)
    return tmp


def extract_masks(frame_dir: Path, out_dir: Path, *,
                  objects: list[tuple[str, str]],
                  table: str | None = None):
    """For each (slug, prompt), run Grounded-DINO on frame 0 + SAM2-video
    propagation across all frames; save binary masks. `table` (if given) is
    a separate prompt that gets the LARGEST box."""
    frame_dir = Path(frame_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sam] loading SAM2 + Grounding-DINO …")
    img_pred = SAM2ImagePredictor(build_sam2(SAM2_CFG, str(SAM2_CKPT)))
    video_pred = build_sam2_video_predictor(SAM2_CFG, str(SAM2_CKPT))
    dino_proc = AutoProcessor.from_pretrained(DINO_ID)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(DEVICE)

    jpg_dir = _to_jpg_dir(frame_dir)
    frame0_path = sorted(jpg_dir.glob("*.jpg"))[0]
    rgb0 = np.asarray(Image.open(frame0_path).convert("RGB"))
    H, W = rgb0.shape[:2]
    print(f"[sam] frame size {H}x{W}; init video predictor on {jpg_dir}")
    state = video_pred.init_state(video_path=str(jpg_dir))

    targets: list[tuple[str, str, bool]] = [(slug, p, False) for slug, p in objects]
    if table is not None:
        targets.append(("table", table, True))

    for slug, prompt, biggest in targets:
        print(f"\n=== {slug}  prompt={prompt!r}  (biggest={biggest}) ===")
        box = _detect_box(rgb0, prompt, dino_proc, dino_model, biggest=biggest)
        if box is None:
            print(f"  no detection; skipping")
            continue

        img_pred.set_image(rgb0)
        m0, scores, _ = img_pred.predict(box=box[None, :], multimask_output=biggest)
        if biggest:
            m0 = m0[int(np.argmax(scores))].astype(bool)
        else:
            m0 = m0[0].astype(bool)
        print(f"  frame0 box={box.tolist()}  mask area={m0.sum():,} ({100*m0.sum()/(H*W):.1f}%)")

        video_pred.reset_state(state)
        video_pred.add_new_mask(state, 0, 1, torch.from_numpy(m0))
        masks_dir = out_dir / slug / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        n_saved = 0
        for fi, oids, masks in video_pred.propagate_in_video(state):
            for oid, m in zip(oids, masks):
                if oid != 1: continue
                mask = (m > 0).cpu().numpy().squeeze().astype(bool)
                if mask.sum() < 0.005 * H * W:
                    continue
                Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
                    masks_dir / f"{fi:06d}.png")
                n_saved += 1
        print(f"  saved {n_saved} masks → {masks_dir}")
        (out_dir / slug / "meta.json").write_text(json.dumps({
            "prompt": prompt, "frame0_box": box.tolist(), "n_frames": n_saved,
            "biggest": biggest,
        }, indent=2))

    if jpg_dir != frame_dir:
        shutil.rmtree(jpg_dir)


def _parse_object(s: str) -> tuple[str, str]:
    slug, prompt = s.split("|", 1)
    return slug.strip(), prompt.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--object", type=_parse_object, action="append", default=[],
                    help="slug|prompt pair; pass multiple times")
    ap.add_argument("--table", type=str, default=None,
                    help="text prompt for table (gets largest box)")
    args = ap.parse_args()
    extract_masks(args.frames_dir, args.out_dir, objects=args.object, table=args.table)


if __name__ == "__main__":
    main()
