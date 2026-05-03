"""Wan 2.1 I2V experiment: orbit video around an isolated object.

Takes an RGBA crop (e.g. one of pipeline.object_meshes' picked views) and
generates a 360° orbit video with the camera moving around a static object
on a neutral background. Uses the Remade-AI/360-Orbit LoRA for orbital motion.

CLI usage (diorama-pipeline env has diffusers + Wan):
    python -m pipeline.wan_orbit <image_path> <out_video.mp4> [--prompt ...] [--lora-scale 0.95]

Outputs:
    out_video.mp4    49 frames @ 16 fps (~3 s) at 832x480
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from diffusers import WanImageToVideoPipeline
from diffusers.utils import export_to_video

MODEL_ID = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
LORA_ORBIT = "Remade-AI/360-Orbit"
TARGET_HW = (480, 832)
NUM_FRAMES = 49
FPS = 16

DEFAULT_PROMPT = (
    "A static physical object on a neutral studio background. The camera moves "
    "smoothly in a complete 360 degree circle around the object at constant "
    "height and radius, revealing the back and sides. The object stays fixed "
    "and rigid; only the camera moves. Photographic clarity, even diffuse "
    "lighting, locked exposure."
)
DEFAULT_NEG = (
    "blurry, distorted geometry, morphing object, jittery camera, "
    "scene change, color shift, multiple objects, low quality"
)


def prepare_image(path: Path, target_hw=TARGET_HW, bg=(255, 255, 255)) -> Image.Image:
    """Load image. If RGBA, composite onto neutral bg. Pad-to-fit so we don't
    crop the object."""
    img = Image.open(path)
    if img.mode == "RGBA":
        bg_img = Image.new("RGB", img.size, bg)
        bg_img.paste(img, mask=img.split()[-1])
        img = bg_img
    else:
        img = img.convert("RGB")

    # Letterbox to (th, tw) preserving aspect
    th, tw = target_hw
    sw, sh = img.size
    scale = min(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def run_wan_orbit(image_path: Path, out_path: Path, *,
                  prompt: str = DEFAULT_PROMPT,
                  negative_prompt: str = DEFAULT_NEG,
                  lora: str | None = LORA_ORBIT,
                  lora_scale: float = 0.95,
                  num_frames: int = NUM_FRAMES,
                  num_inference_steps: int = 30,
                  guidance_scale: float = 5.0,
                  seed: int = 42):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[wan] loading {MODEL_ID}…")
    t0 = time.time()
    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to("cuda")
    if lora:
        print(f"[wan] LoRA {lora} @ scale={lora_scale}")
        pipe.load_lora_weights(lora, adapter_name="orbit")
        pipe.set_adapters("orbit", adapter_weights=lora_scale)
    print(f"[wan] ready in {time.time()-t0:.1f}s, VRAM "
          f"{torch.cuda.memory_allocated()/1e9:.1f} GB")

    image = prepare_image(image_path)
    debug_path = out_path.with_suffix(".input.png")
    image.save(debug_path)
    print(f"[wan] input → {debug_path}  size={image.size}")

    print(f"[wan] generating {num_frames} frames @ {TARGET_HW[1]}x{TARGET_HW[0]}, "
          f"steps={num_inference_steps}…")
    t0 = time.time()
    video = pipe(
        image=image, prompt=prompt, negative_prompt=negative_prompt,
        height=TARGET_HW[0], width=TARGET_HW[1],
        num_frames=num_frames, num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=torch.Generator("cuda").manual_seed(seed),
    ).frames[0]
    print(f"[wan] generation: {time.time()-t0:.1f}s, peak VRAM "
          f"{torch.cuda.max_memory_allocated()/1e9:.1f} GB")

    export_to_video(video, str(out_path), fps=FPS)
    print(f"[wan] wrote {out_path} ({out_path.stat().st_size/1e6:.1f} MB, {num_frames} frames)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--negative-prompt", type=str, default=DEFAULT_NEG)
    ap.add_argument("--lora", type=str, default=LORA_ORBIT)
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--lora-scale", type=float, default=0.95)
    ap.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_wan_orbit(
        args.image, args.out, prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        lora=None if args.no_lora else args.lora, lora_scale=args.lora_scale,
        num_frames=args.num_frames, num_inference_steps=args.steps,
        guidance_scale=args.cfg, seed=args.seed,
    )


if __name__ == "__main__":
    main()
