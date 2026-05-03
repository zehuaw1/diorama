#!/usr/bin/env bash
# Diorama checkpoint download.
#
# Auto-downloaded on first model-load (no action needed):
#   - DA3 weights (HuggingFace cache at HF_HOME)
#   - Hunyuan3D-2 / 2mv weights (HuggingFace cache at HF_HOME)
#   - Grounding-DINO (loaded via transformers, also HF cache)
#
# Manual download (this script):
#   - SAM 2.1 hiera-large checkpoint  (sam2.build_sam needs a local path)
#   - mega-sam deps (RAFT + DepthAnything-v1) — only with --or2s
#
# Usage:
#   bash scripts/download_checkpoints.sh           # SAM2 only (our pipeline)
#   bash scripts/download_checkpoints.sh --or2s    # + RAFT + DA-v1 (OR2S only)
# Requires OPENREAL2SIM=/path/to/OpenReal2Sim when --or2s.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_ROOT="/work/$USER/cache"
ENV_DIORAMA="/work/$USER/.conda/envs/diorama"
CONDA_ACTIVATE="${CONDA_ACTIVATE:-/opt/miniconda/bin/activate}"

# shellcheck disable=SC1091
source "$CONDA_ACTIVATE" "$ENV_DIORAMA"
export HF_HOME="$CACHE_ROOT/huggingface"

INCLUDE_OR2S=0
[[ "${1:-}" == "--or2s" ]] && INCLUDE_OR2S=1

stage() { echo; echo "=== $1 ==="; }

stage "SAM 2.1 hiera-large checkpoint (used by pipeline.sam_masks)"
mkdir -p "$REPO_ROOT/third_party/Grounded-SAM-2/checkpoints"
SAM2="$REPO_ROOT/third_party/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"
[ -f "$SAM2" ] || wget -O "$SAM2" \
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"

if [ "$INCLUDE_OR2S" -eq 1 ]; then
    : "${OPENREAL2SIM:?Set OPENREAL2SIM=/path/to/OpenReal2Sim before --or2s}"

    stage "DepthAnything-vitl checkpoint (mega-sam dep, OR2S baseline only)"
    mkdir -p "$OPENREAL2SIM/third_party/mega-sam/Depth-Anything/checkpoints"
    DA="$OPENREAL2SIM/third_party/mega-sam/Depth-Anything/checkpoints/depth_anything_vitl14.pth"
    [ -f "$DA" ] || wget -O "$DA" \
        "https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth"

    stage "RAFT-things checkpoint (mega-sam camera tracking, OR2S baseline only)"
    mkdir -p "$OPENREAL2SIM/third_party/mega-sam/cvd_opt"
    RAFT="$OPENREAL2SIM/third_party/mega-sam/cvd_opt/raft-things.pth"
    [ -f "$RAFT" ] || wget -O "$RAFT" \
        "https://huggingface.co/datasets/licesma/raft_things/resolve/main/raft-things.pth"
fi

echo
echo "=== Done. ==="
echo "DA3, Hunyuan3D-2, and Grounding-DINO weights auto-download to HF_HOME=$HF_HOME"
echo "on first model load."
