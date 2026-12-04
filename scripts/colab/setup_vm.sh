#!/usr/bin/env bash
# One-shot setup of a fresh Google Colab GPU VM (L4) for this project.
# Runs ON the VM as root. Idempotent: safe to re-run after a partial failure.
#
# Launch it from the local machine with the helper (runs in the background,
# log in /content/logs/setup_vm.log):
#
#     scripts/colab/vm_run.sh -s cutlery scripts/colab/setup_vm.sh
#
# Options (environment variables):
#   REPO_URL      repository to clone  (default: https://github.com/Yew02/physical-ai26-course-project.git)
#   REPO_DIR      clone location       (default: /content/physical-ai26-course-project)
#   REPO_BRANCH   branch to check out  (default: main); re-running pulls its latest commit
#   GIT_NAME      git user.name on the VM (the <who> in run names; default: Yew02)
#   SECRETS_SRC   uploaded secrets file to install as ~/.config/phy-ai-11/secrets.env (chmod 600)
#   INSTALL_GEN=1 also create the general environment .venv (verify / training)
#   SMOKE=1       finish with a 2-attempt state-machine recording and save
#                 frames to /content/smoke_frames (checks camera rendering)
#
# Why each step is needed on Colab (found on 2026-12-04, driver 580.82.07):
#   - The container sets NVIDIA_DRIVER_CAPABILITIES=compute,utility, but the
#     graphics/ray-tracing driver libraries (libGLX_nvidia, libEGL_nvidia,
#     libnvidia-rtcore, libnvoptix) are present in /usr/lib64-nvidia.
#     Only the Vulkan ICD and the glvnd EGL vendor files are missing, and the
#     directory is not in the ld cache.
#   - Isaac Sim exits with a segfault (exit 139) AFTER "Exiting the app";
#     the dataset is already closed and loads fine. Judge runs by the log,
#     not by the exit code.
set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/Yew02/physical-ai26-course-project.git}"
REPO_DIR="${REPO_DIR:-/content/physical-ai26-course-project}"
REPO_BRANCH="${REPO_BRANCH:-main}"
NVLIB=/usr/lib64-nvidia
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "== $* == ($(date -u +%H:%M:%S))"; }
die()  { echo "SETUP_VM_FAILED: $*"; exit 1; }

step "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "no GPU"
[ -f "${NVLIB}/libGLX_nvidia.so.0" ] || die "${NVLIB}/libGLX_nvidia.so.0 missing: this VM has no graphics driver libraries"

step "System packages"
apt-get -qq update >/dev/null
apt-get -qq install -y \
    vulkan-tools libvulkan1 libglu1-mesa libxt6 libx11-6 libxrandr2 libxinerama1 \
    libxcursor1 libxi6 cmake build-essential ffmpeg git git-lfs >/dev/null \
    || die "apt-get install failed"

step "Vulkan ICD / EGL vendor / ld cache"
mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
cat > /etc/vulkan/icd.d/nvidia_icd.json <<EOF
{"file_format_version":"1.0.1","ICD":{"library_path":"${NVLIB}/libGLX_nvidia.so.0","api_version":"1.4.312"}}
EOF
cat > /usr/share/glvnd/egl_vendor.d/10_nvidia.json <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"${NVLIB}/libEGL_nvidia.so.0"}}
EOF
echo "${NVLIB}" > /etc/ld.so.conf.d/000-nvidia.conf
ldconfig
# Capture first: `vulkaninfo | grep -q` gets SIGPIPE under pipefail and looks like a failure.
vkinfo="$(vulkaninfo 2>/dev/null)"
grep -q "deviceName.*NVIDIA" <<<"${vkinfo}" || die "Vulkan does not see the NVIDIA GPU"
grep -q VK_KHR_ray_tracing_pipeline <<<"${vkinfo}" || die "no ray tracing support"
echo "Vulkan OK (NVIDIA device, ray tracing available)"

step "uv"
export PATH="${HOME}/.local/bin:${PATH}"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version || die "uv missing"

step "Repository"
if [ ! -d "${REPO_DIR}/.git" ]; then
    git clone "${REPO_URL}" "${REPO_DIR}" || die "clone failed"
fi
cd "${REPO_DIR}" || die "cannot cd to ${REPO_DIR}"
git fetch -q origin || die "fetch failed"
git checkout -q "${REPO_BRANCH}" && git pull -q --ff-only origin "${REPO_BRANCH}" || die "cannot check out ${REPO_BRANCH}"
git config user.name "${GIT_NAME:-Yew02}"
git remote get-url upstream >/dev/null 2>&1 \
    || git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project
git log --oneline -1

if [ -n "${SECRETS_SRC:-}" ] && [ -f "${SECRETS_SRC}" ]; then
    mkdir -p "${HOME}/.config/phy-ai-11" && chmod 700 "${HOME}/.config/phy-ai-11"
    install -m 600 "${SECRETS_SRC}" "${HOME}/.config/phy-ai-11/secrets.env" && rm -f "${SECRETS_SRC}"
    echo "secrets installed"
fi

step "Simulator environment (.venv-sim, ~20 GB, ~20 min)"
# Check installed distributions, not imports: importing isaacsim outside the app fails.
if [ -x .venv-sim/bin/python ] && .venv-sim/bin/python -c "
import importlib.metadata as md
for n in ('isaacsim', 'isaaclab', 'leisaac', 'lerobot', 'simulator'): md.version(n)
" 2>/dev/null; then
    echo ".venv-sim already installed"
else
    make install-sim || die "make install-sim failed"
fi

if [ "${INSTALL_GEN:-0}" = 1 ]; then
    step "General environment (.venv)"
    make install-gen || die "make install-gen failed"
fi

if [ "${SMOKE:-0}" = 1 ]; then
    step "Smoke test: 2 state-machine attempts with cameras"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh
    rm -rf datasets/smoke/cutlery-smoke
    timeout 2400 python scripts/datagen/generate.py \
        --task HCIS-CutleryArrangement-SingleArm-v0 --num_demos 2 \
        --device cuda --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id smoke/cutlery-smoke
    echo "generate.py exit=$? (139 at shutdown is expected)"
    python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('smoke/cutlery-smoke', root='datasets/smoke/cutlery-smoke')
print('SMOKE_DATASET_OK', ds.num_episodes, 'episodes', ds.num_frames, 'frames')
" || die "smoke dataset does not load"
    mkdir -p /content/smoke_frames
    for cam in front wrist; do
        f=$(ls datasets/smoke/cutlery-smoke/videos/observation.images.${cam}/chunk-*/file-*.mp4 | head -1)
        for t in 0.5 8 20; do
            ffmpeg -loglevel error -y -ss "${t}" -i "${f}" -frames:v 1 "/content/smoke_frames/${cam}_${t}s.png"
        done
    done
    ls /content/smoke_frames
fi

echo
echo "SETUP_VM_OK"
