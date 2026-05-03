#!/usr/bin/env bash
# Diorama env setup — builds the two conda envs needed by run_e2e.py.
#
# Stack: torch 2.7+cu128 (Blackwell sm_120 compatible), DA3 (this repo's
# submodule), gsplat, Open3D, MAtCha, Hunyuan3D-2/2mv, SAM2 + Grounded-DINO,
# MoGe, MuJoCo, OpenReal2Sim baseline deps.
#
# Two envs, separated because Hy3D pins older diffusers/transformers that
# fight DA3's flash-attn build:
#   diorama-pipeline   DA3 + 3DGS + per-frame geometry stages
#   diorama            Hy3D + SAM2 + (optional) OpenReal2Sim baseline
#
# Usage:
#   bash scripts/setup_env.sh
#
# Idempotent — safe to re-run if a stage fails. apt/pip skip already-installed
# work; conda env create is conditional.

set -euo pipefail

# ────────────────────────────────────────────────────────────────────────────
# Paths — edit if your cluster differs.
# ────────────────────────────────────────────────────────────────────────────
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PIPELINE="/work/$USER/.conda/envs/diorama-pipeline"
ENV_DIORAMA="/work/$USER/.conda/envs/diorama"
CACHE_ROOT="/work/$USER/cache"
CONDA_BIN="${CONDA_BIN:-/opt/miniconda/bin/conda}"
CONDA_ACTIVATE="${CONDA_ACTIVATE:-/opt/miniconda/bin/activate}"

# Optional: path to an OpenReal2Sim clone if you want the baseline to work
# in the `diorama` env. Set OPENREAL2SIM=/path/to/OpenReal2Sim before running
# this script, or leave empty to skip OR2S setup.
OPENREAL2SIM="${OPENREAL2SIM:-}"

# Build-time CUDA env. cluster has cuda-12.9 + cuda-13.x; cu128 wheels need 12.x.
if [ -z "${CUDA_HOME:-}" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12; do
        if [ -d "$cand" ]; then export CUDA_HOME="$cand"; break; fi
    done
fi
: "${CUDA_HOME:?No CUDA 12.x toolkit found under /usr/local/}"
export PATH="$CUDA_HOME/bin:$PATH"
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX"
export MAX_JOBS=2
export MAKEFLAGS="-j2"
export CMAKE_BUILD_PARALLEL_LEVEL=2

stage() { echo; echo "=== [$1] $2 ==="; }

stage "1/12" "System packages (apt, sudo required)"
sudo apt-get update
sudo apt-get install -y \
    build-essential cmake ninja-build pkg-config \
    libopenblas-dev libspatialindex-dev \
    libboost-dev libboost-system-dev libboost-program-options-dev \
    ffmpeg libgl1 libglu1-mesa libegl1 libxrender1 libsm6 \
    git git-lfs wget curl
git lfs install --skip-repo

stage "2/12" "Verify CUDA toolkit"
nvcc --version
echo "Using CUDA_HOME=$CUDA_HOME"

stage "3/12" "Cache dirs on /work"
mkdir -p "$CACHE_ROOT"/{huggingface,torch,torch_extensions,hy3dgen}
export HF_HOME="$CACHE_ROOT/huggingface"
export TORCH_HOME="$CACHE_ROOT/torch"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions"
export HY3DGEN_MODELS="$CACHE_ROOT/hy3dgen"
echo "Cache → $CACHE_ROOT"

stage "4/12" "Init submodules (DA3, Grounded-SAM-2, Hunyuan3D-2)"
cd "$REPO_ROOT"
git submodule update --init --depth 1 \
    third_party/Depth-Anything-3 \
    third_party/Grounded-SAM-2 \
    third_party/Hunyuan3D-2 || true

# ────────────────────────────────────────────────────────────────────────────
# diorama-pipeline env (DA3 + 3DGS + per-frame geometry)
# ────────────────────────────────────────────────────────────────────────────
stage "5/12" "Conda env: diorama-pipeline (Python 3.11)"
if [ ! -d "$ENV_PIPELINE" ]; then
    "$CONDA_BIN" create --prefix "$ENV_PIPELINE" python=3.11 -y
fi
# shellcheck disable=SC1091
source "$CONDA_ACTIVATE" "$ENV_PIPELINE"
echo "Active python: $(which python) ($(python --version))"
pip install --upgrade pip wheel setuptools packaging

stage "6/12" "diorama-pipeline: torch 2.7+cu128"
pip install --upgrade torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
arches = torch.cuda.get_arch_list()
assert any("sm_12" in a for a in arches) or "sm_120" in arches, \
    f"Blackwell (sm_120) missing from {arches}"
print(f"OK torch={torch.__version__} arches={arches}")
x = torch.randn(8, 8, device="cuda"); _ = (x @ x.T).sum().item()
PY

stage "7/12" "diorama-pipeline: DA3 + gsplat + Open3D + supporting libs"
pip install -e "$REPO_ROOT/third_party/Depth-Anything-3"
pip install gsplat open3d trimesh plyfile imageio scipy numpy "Pillow<11"
pip install matplotlib tqdm einops opencv-python-headless safetensors

# ────────────────────────────────────────────────────────────────────────────
# diorama env (Hy3D + SAM2 + OpenReal2Sim baseline)
# ────────────────────────────────────────────────────────────────────────────
stage "8/12" "Conda env: diorama (Python 3.10)"
if [ ! -d "$ENV_DIORAMA" ]; then
    "$CONDA_BIN" create --prefix "$ENV_DIORAMA" python=3.10 -y
fi
# shellcheck disable=SC1091
source "$CONDA_ACTIVATE" "$ENV_DIORAMA"
echo "Active python: $(which python) ($(python --version))"
pip install --upgrade pip wheel setuptools packaging

stage "9/12" "diorama: torch 2.7+cu128 + xformers + torch-scatter"
pip install --upgrade torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
pip install xformers --index-url https://download.pytorch.org/whl/cu128
TORCH_TAG=$(python -c "import torch; print(torch.__version__)")
pip install --force-reinstall --no-deps torch-scatter \
    -f "https://data.pyg.org/whl/torch-${TORCH_TAG}.html"

stage "10/12" "diorama: Python deps (Hy3D / SAM2 / image stack) + MoGe + MuJoCo"
pip install --no-cache-dir \
    "numpy<2" "matplotlib==3.9.2" "pillow==11.0.0" "tqdm==4.67.1" \
    "opencv-python-headless==4.9.0.80" "PyYAML==6.0.2" "einops==0.8.1" \
    "huggingface-hub[cli]==0.29.2" "imageio==2.36.0" "timm==1.0.19" \
    "safetensors==0.6.2" "scipy==1.15.3" "wandb==0.21.3" gdown \
    "ninja==1.11.1" "kornia==0.7.4" plotly \
    gradio supervision hydra-core "transformers==4.49.0" iopath \
    "diffusers==0.30.0" \
    open3d \
    rembg onnxruntime-gpu "pymeshlab==2023.12.post3" xatlas pybind11 \
    pygltflib accelerate \
    probreg Rtree \
    trimesh tyro loguru lxml transforms3d \
    h5py "ruamel.yaml==0.18.6" "transformations==2024.6.1" \
    pyliblzfse requests
pip install "git+https://github.com/microsoft/MoGe.git@72fdee98935d93b69f7ce0a1369cfd6e2573fc2f"
pip install "mujoco>=3.2"

# Grounded-SAM-2: editable install from our submodule (used by pipeline.sam_masks)
pushd "$REPO_ROOT/third_party/Grounded-SAM-2" > /dev/null
pip install -e .
popd > /dev/null

# Hunyuan3D-2: editable install + 2 CUDA exts (used by pipeline.object_meshes)
pushd "$REPO_ROOT/third_party/Hunyuan3D-2" > /dev/null
pip install -e .
pushd hy3dgen/texgen/custom_rasterizer > /dev/null && python setup.py install && popd > /dev/null
pushd hy3dgen/texgen/differentiable_renderer > /dev/null && python setup.py install && popd > /dev/null
popd > /dev/null

# ────────────────────────────────────────────────────────────────────────────
# OpenReal2Sim third-party submodules (only if OPENREAL2SIM is set)
# ────────────────────────────────────────────────────────────────────────────
stage "11/12" "OpenReal2Sim baseline extras (mega-sam, ObjectClear) — only if OPENREAL2SIM set"
if [ -z "$OPENREAL2SIM" ]; then
    echo "Skipping OR2S baseline setup (set OPENREAL2SIM=/path/to/OpenReal2Sim to enable)."
else
    cd "$OPENREAL2SIM"
    # Only the OR2S-specific deps. Grounded-SAM-2 + Hunyuan3D-2 are already
    # installed from our submodules above; OR2S can use them via Python imports.
    git submodule update --init --depth 1 \
        third_party/mega-sam \
        third_party/ObjectClear
    git -C third_party/mega-sam submodule update --init --recursive --depth 1 || true

    # mega-sam patches: tensor.type() → tensor.scalar_type() (5 files), gencode pin
    MEGA_BASE="$OPENREAL2SIM/third_party/mega-sam/base"
    sed -i 's/\.type()/.scalar_type()/g' \
        "$MEGA_BASE/src/correlation_kernels.cu" \
        "$MEGA_BASE/src/altcorr_kernel.cu" \
        "$MEGA_BASE/thirdparty/lietorch/lietorch/src/lietorch_cpu.cpp" \
        "$MEGA_BASE/thirdparty/lietorch/lietorch/src/lietorch_gpu.cu" \
        "$MEGA_BASE/thirdparty/lietorch/lietorch/extras/corr_index_kernel.cu" || true
    if grep -q "compute_70,code=sm_70" "$MEGA_BASE/setup.py" 2>/dev/null; then
        sed -i \
            -e "s|'-gencode=arch=compute_70,code=sm_70',|'-gencode=arch=compute_89,code=sm_89',|" \
            -e "s|'-gencode=arch=compute_75,code=sm_75',|'-gencode=arch=compute_90,code=sm_90',|" \
            -e "s|'-gencode=arch=compute_86,code=sm_86',|'-gencode=arch=compute_86,code=sm_86',\n                    '-gencode=arch=compute_120,code=sm_120',\n                    '-gencode=arch=compute_120,code=compute_120',|g" \
            "$MEGA_BASE/setup.py"
    fi
    pushd "$MEGA_BASE" > /dev/null
    rm -rf build droid_backends.egg-info lietorch.egg-info
    python setup.py install
    popd > /dev/null

    SITE_PKGS=$(python -c "import site; print(site.getsitepackages()[0])")
    echo "$OPENREAL2SIM/third_party/ObjectClear" > "$SITE_PKGS/objectclear.pth"
    echo "$OPENREAL2SIM" > "$SITE_PKGS/openreal2sim.pth"
fi

stage "12/12" "Done"
cat <<MSG

Both envs ready.

In any new shell, set the cache env vars (or add them to ~/.zshrc / ~/.bashrc):
  export HF_HOME=$CACHE_ROOT/huggingface
  export TORCH_HOME=$CACHE_ROOT/torch
  export TORCH_EXTENSIONS_DIR=$CACHE_ROOT/torch_extensions
  export HY3DGEN_MODELS=$CACHE_ROOT/hy3dgen

Activate envs as needed:
  source $CONDA_ACTIVATE $ENV_PIPELINE   # for DA3 / 3DGS / geometry stages
  source $CONDA_ACTIVATE $ENV_DIORAMA    # for Hy3D / SAM / OR2S baseline

Next: bash scripts/download_checkpoints.sh
Then: python run_e2e_eval.py
MSG
